//! CPU topology discovery and the accelerator core-binding partition
//! policy, mirroring upstream commit `7008148`
//! (`deep_cluster/topology/cpu.py` NEW +86, `deep_cluster/hardware/cpu.py`
//! NEW +69, unit tests `tests/unit/test_topology_bind.py` NEW +105).
//!
//! Ported, exactly:
//!
//! * [`CpuEntry`] — one logical CPU's coordinates (logical id, NUMA node,
//!   socket/package, physical core within the package).
//! * [`parse_cpu_list`] — sysfs `cpulist` range-list parsing
//!   (`"0-3,8,10-11"`).
//! * [`CpuTopology`] — the machine's CPU inventory, built purely from
//!   sysfs text ([`CpuTopology::from_parts`]) or read from a sysfs mount
//!   ([`CpuTopology::from_sysfs`], testable against a fixture tree via
//!   [`CpuTopology::from_sysfs_root`]), with the query helpers
//!   [`CpuTopology::physical_core_cpus_by_numa`] and
//!   [`CpuTopology::numa_nodes_for_logical_cpus`].
//! * [`CpuTopology::which_numa_pci`] — the GPU→NUMA lookup
//!   (`/sys/bus/pci/devices/<bus>/numa_node`), parsed by
//!   [`parse_numa_node`]).
//! * [`DeviceCpuPartition`] + [`CpuTopology::device_cpu_partition`] —
//!   the per-accelerator physical-core partition policy, with
//!   [`split_cores`] as its even-split-with-remainder primitive.
//!
//! Documented divergences — our engine is single-process per the README
//! contract, so upstream's libnuma/psutil syscall layer is **not**
//! ported:
//!
//! * **Application is deferred.** The policy computes and *returns* the
//!   CPU sets; binding them via `sched_setaffinity` / `set_mempolicy` is
//!   the caller's job (upstream pins through libnuma/psutil in
//!   `deep_cluster/hardware/cpu.py`).
//! * **The Ascend `_BOARD_LAYOUT` is not ported** — there is no NPU
//!   backend; only the NVIDIA PCI sysfs path of `which_numa_pci` is.
//! * **Upstream's `assert rem == 0`** on the quota division is returned
//!   as a [`TopologyError::CoresNotDivisible`] instead (our panic-free
//!   input contract).
//! * The device table (each accelerator's NUMA node, upstream-discovered
//!   from PCI bus ids) is supplied explicitly to
//!   [`CpuTopology::device_cpu_partition_for_devices`]; the plain
//!   [`CpuTopology::device_cpu_partition`] uses the deep_cluster default
//!   of one accelerator per CPU-bearing NUMA node.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Upper bound on the CPUs a single `cpulist` may expand to (defence in
/// depth against absurd ranges such as `0-4294967295`; real hosts stay
/// six orders of magnitude below it).
const MAX_CPU_LIST: usize = 1 << 20;

/// Errors from topology construction and the core-binding partition
/// policy (upstream raises `ValueError`/`AssertionError`; we report —
/// never panic on input).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TopologyError {
    /// An online CPU is missing from every NUMA node `cpulist` —
    /// upstream rejects the topology in that case.
    CpuMissingFromNuma {
        /// The online CPU no NUMA node claims.
        cpu: u32,
    },
    /// An online CPU has no `core_id` / `physical_package_id`.
    CpuMissingId {
        /// The CPU lacking the value.
        cpu: u32,
        /// Which sysfs field was missing.
        field: &'static str,
    },
    /// Conflicting duplicate `core_id` / `physical_package_id` values for
    /// one CPU.
    ConflictingId {
        /// The CPU with two different values.
        cpu: u32,
        /// Which sysfs field conflicts.
        field: &'static str,
        /// The first value seen.
        first: u32,
        /// The contradicting value.
        second: u32,
    },
    /// A CPU appears in two NUMA nodes' `cpulist`s.
    CpuOnMultipleNuma {
        /// The CPU claimed by two nodes.
        cpu: u32,
        /// The first claiming node.
        first: u32,
        /// The second claiming node.
        second: u32,
    },
    /// `physical_core_count % device_count != 0` — upstream asserts the
    /// quota division is exact; this port returns the error instead.
    CoresNotDivisible {
        /// Total physical cores on the host.
        physical_core_count: usize,
        /// Devices to partition those cores across.
        device_count: usize,
    },
    /// SMT width not uniform across physical cores, or not one of
    /// `{1, 2}`.
    UnsupportedSmtWidth {
        /// The distinct SMT widths observed (sorted).
        widths: Vec<usize>,
    },
    /// The device table is empty.
    NoDevices,
    /// `physical_index` outside the device table.
    InvalidDeviceIndex {
        /// The caller's device index.
        physical_index: usize,
        /// Number of devices in the table.
        device_count: usize,
    },
    /// A device's NUMA node has no CPUs (not part of the topology).
    InvalidDeviceNode {
        /// The node the device claims.
        node: u32,
    },
    /// A socket hosts devices on multiple NUMA nodes.
    SocketHasDevicesOnMultipleNodes {
        /// The offending socket.
        socket: u32,
        /// The distinct device nodes on that socket (sorted).
        nodes: Vec<u32>,
    },
    /// A NUMA node spans multiple CPU sockets (its socket is ambiguous).
    NodeSpansSockets {
        /// The offending node.
        node: u32,
        /// The sockets it spans (sorted).
        sockets: Vec<u32>,
    },
    /// Fewer than `quota` cores could be assigned after the local-node
    /// split and the same-socket companion spill.
    QuotaUnmet {
        /// The device being placed.
        physical_index: usize,
        /// The exact core quota for one device.
        quota: usize,
        /// Cores actually assigned.
        assigned: usize,
    },
    /// `sys/devices/system/cpu/cpuN/topology` is missing (or its files).
    MissingCpuTopology {
        /// The CPU whose topology directory is missing.
        cpu: u32,
    },
    /// A sysfs scalar could not be parsed.
    MalformedSysfsValue {
        /// The file that was read.
        path: String,
        /// The offending (trimmed) contents.
        value: String,
    },
    /// A PCI bus id that cannot name a device directory under
    /// `/sys/bus/pci/devices`.
    InvalidBusId {
        /// The rejected bus id.
        bus_id: String,
    },
}

impl std::fmt::Display for TopologyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TopologyError::CpuMissingFromNuma { cpu } => {
                write!(f, "online cpu {cpu} is missing from the NUMA topology")
            }
            TopologyError::CpuMissingId { cpu, field } => {
                write!(f, "online cpu {cpu} has no {field}")
            }
            TopologyError::ConflictingId {
                cpu,
                field,
                first,
                second,
            } => write!(
                f,
                "cpu {cpu} has conflicting {field} values: {first} vs {second}"
            ),
            TopologyError::CpuOnMultipleNuma { cpu, first, second } => write!(
                f,
                "cpu {cpu} appears in multiple NUMA nodes: {first} and {second}"
            ),
            TopologyError::CoresNotDivisible {
                physical_core_count,
                device_count,
            } => write!(
                f,
                "physical core count {physical_core_count} is not divisible by the \
                 device count {device_count} (upstream asserts this)"
            ),
            TopologyError::UnsupportedSmtWidth { widths } => write!(
                f,
                "SMT width must be uniform and in {{1, 2}} (observed {widths:?})"
            ),
            TopologyError::NoDevices => write!(f, "device table is empty"),
            TopologyError::InvalidDeviceIndex {
                physical_index,
                device_count,
            } => write!(
                f,
                "physical index {physical_index} outside the device table \
                 (device count {device_count})"
            ),
            TopologyError::InvalidDeviceNode { node } => write!(
                f,
                "device NUMA node {node} has no CPUs (not part of the topology)"
            ),
            TopologyError::SocketHasDevicesOnMultipleNodes { socket, nodes } => write!(
                f,
                "socket {socket} has devices on multiple NUMA nodes {nodes:?}"
            ),
            TopologyError::NodeSpansSockets { node, sockets } => {
                write!(f, "NUMA node {node} spans multiple CPU sockets {sockets:?}")
            }
            TopologyError::QuotaUnmet {
                physical_index,
                quota,
                assigned,
            } => write!(
                f,
                "device {physical_index} quota {quota} unmet: only {assigned} cores assigned"
            ),
            TopologyError::MissingCpuTopology { cpu } => write!(
                f,
                "missing /sys/devices/system/cpu/cpu{cpu}/topology for online cpu {cpu}"
            ),
            TopologyError::MalformedSysfsValue { path, value } => {
                write!(f, "malformed value {value:?} in {path}")
            }
            TopologyError::InvalidBusId { bus_id } => {
                write!(f, "invalid PCI bus id {bus_id:?}")
            }
        }
    }
}

impl std::error::Error for TopologyError {}

/// Maps a [`TopologyError`] into the `io::Result` used by the sysfs
/// readers: the missing-per-CPU-topology case is `NotFound`, a rejected
/// PCI bus id is `InvalidInput`, and every other (data) case is
/// `InvalidData`. The error payload stays a `TopologyError`, so callers
/// can downcast.
impl From<TopologyError> for std::io::Error {
    fn from(e: TopologyError) -> std::io::Error {
        let kind = match &e {
            TopologyError::MissingCpuTopology { .. } => std::io::ErrorKind::NotFound,
            TopologyError::InvalidBusId { .. } => std::io::ErrorKind::InvalidInput,
            _ => std::io::ErrorKind::InvalidData,
        };
        std::io::Error::new(kind, e)
    }
}

/// One logical CPU's topology coordinates (upstream `7008148`,
/// `deep_cluster/topology/cpu.py::CpuEntry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuEntry {
    /// Logical CPU id (the `cpuN` in sysfs paths).
    pub logical: u32,
    /// NUMA node the logical CPU belongs to.
    pub numa_node: u32,
    /// Socket / physical package id.
    pub socket: u32,
    /// Physical core id within the package.
    pub core: u32,
}

/// Parses a sysfs CPU range list such as `"0-3,8,10-11"` (upstream
/// `7008148`, `deep_cluster/topology/cpu.py::parse_cpu_list`): comma
/// separated single ids or `lo-hi` ranges, whitespace tolerated.
///
/// The result is always strictly ascending — overlapping, unordered or
/// malformed lists (empty elements, `hi < lo`, non-numbers, ranges above
/// [`MAX_CPU_LIST`]) yield an empty vector: sysfs never emits them, and
/// [`CpuTopology::from_parts`] then reports the missing CPUs as an error.
/// An empty (or whitespace-only) input is valid and yields an empty
/// vector.
pub fn parse_cpu_list(raw: &str) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Vec::new();
        }
        let (lo, hi) = if let Some((a, b)) = part.split_once('-') {
            let lo = match a.trim().parse::<u32>() {
                Ok(v) => v,
                Err(_) => return Vec::new(),
            };
            let hi = match b.trim().parse::<u32>() {
                Ok(v) => v,
                Err(_) => return Vec::new(),
            };
            (lo, hi)
        } else {
            match part.parse::<u32>() {
                Ok(v) => (v, v),
                Err(_) => return Vec::new(),
            }
        };
        if hi < lo {
            return Vec::new();
        }
        // Bounded expansion (see MAX_CPU_LIST): a hostile range list
        // must not become a denial-of-service allocation.
        let span = hi as u64 - lo as u64 + 1;
        if span > MAX_CPU_LIST as u64 || out.len() as u64 + span > MAX_CPU_LIST as u64 {
            return Vec::new();
        }
        out.extend(lo..=hi);
    }
    // Strictly ascending: valid, non-overlapping, ordered ranges.
    if out.windows(2).any(|w| w[0] >= w[1]) {
        return Vec::new();
    }
    out
}

/// Evenly splits `items` into `count` consecutive shares and returns
/// share `index` (upstream `7008148`,
/// `deep_cluster/topology/cpu.py::split_cores`):
/// `size, extra = divmod(len, count); first = index*size +
/// min(index, extra); take = size + (index < extra)`.
///
/// Degenerate calls (`count == 0`, `index >= count`, empty `items`)
/// yield an empty slice instead of panicking; the shares of
/// `0..count` always tile `items` exactly.
pub fn split_cores<T>(items: &[T], count: usize, index: usize) -> &[T] {
    if count == 0 || index >= count || items.is_empty() {
        return &[];
    }
    let size = items.len() / count;
    let extra = items.len() % count;
    let first = index
        .saturating_mul(size)
        .saturating_add(index.min(extra))
        .min(items.len());
    let take = size
        .saturating_add(usize::from(index < extra))
        .min(items.len() - first);
    &items[first..first + take]
}

/// Parses a sysfs `numa_node` scalar (upstream `7008148`,
/// `deep_cluster/topology/cpu.py`): a (possibly negative) integer; the
/// kernel emits `-1` when it cannot associate a NUMA node, which is
/// surfaced as `Some(-1)` — the caller decides the fallback. Anything
/// unparsable (including an empty file) is `None`.
pub fn parse_numa_node(raw: &str) -> Option<i32> {
    raw.trim().parse::<i32>().ok()
}

/// The CPU inventory of one host (upstream `7008148`,
/// `deep_cluster/topology/cpu.py::CpuTopology`).
///
/// Entries are kept sorted by logical CPU id, ascending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    /// One entry per online logical CPU, ascending by logical id.
    pub entries: Vec<CpuEntry>,
}

impl CpuTopology {
    /// Pure constructor from sysfs-style text (upstream `7008148`,
    /// `deep_cluster/topology/cpu.py`): the `online` CPU list, one
    /// `(node, cpulist)` pair per NUMA node, and the per-logical-CPU
    /// `core_id` / `physical_package_id` tables.
    ///
    /// # Errors
    /// * [`TopologyError::CpuMissingFromNuma`] when an online CPU is
    ///   missing from every NUMA node `cpulist` (upstream rejects the
    ///   topology in that case);
    /// * [`TopologyError::CpuMissingId`] / [`ConflictingId`](TopologyError::ConflictingId)
    ///   for missing or contradictory `core_id` / `physical_package_id`
    ///   values, and [`CpuOnMultipleNuma`](TopologyError::CpuOnMultipleNuma)
    ///   when two nodes claim the same CPU.
    ///
    /// `cpulist` entries for offline CPUs and id pairs for offline CPUs
    /// are ignored, mirroring sysfs (node lists include offline CPUs and
    /// their topology files persist).
    pub fn from_parts(
        online: &str,
        node_cpulists: &[(u32, &str)],
        core_ids: &[(u32, u32)],
        package_ids: &[(u32, u32)],
    ) -> Result<CpuTopology, TopologyError> {
        let online_cpus = parse_cpu_list(online);
        let mut node_of: BTreeMap<u32, u32> = BTreeMap::new();
        for (node, cpulist) in node_cpulists {
            for cpu in parse_cpu_list(cpulist) {
                // Offline CPUs stay unclaimed; online CPUs must be
                // claimed by exactly one node (checked below and in the
                // insert conflict here).
                if !online_cpus.contains(&cpu) {
                    continue;
                }
                if let Some(prev) = node_of.insert(cpu, *node) {
                    if prev != *node {
                        return Err(TopologyError::CpuOnMultipleNuma {
                            cpu,
                            first: prev,
                            second: *node,
                        });
                    }
                }
            }
        }
        let core_of = keyed_id_map(core_ids, "core_id")?;
        let package_of = keyed_id_map(package_ids, "physical_package_id")?;
        let mut entries = Vec::with_capacity(online_cpus.len());
        for &cpu in &online_cpus {
            let numa_node = match node_of.get(&cpu) {
                Some(&node) => node,
                None => return Err(TopologyError::CpuMissingFromNuma { cpu }),
            };
            let core = match core_of.get(&cpu) {
                Some(&core) => core,
                None => {
                    return Err(TopologyError::CpuMissingId {
                        cpu,
                        field: "core_id",
                    })
                }
            };
            let socket = match package_of.get(&cpu) {
                Some(&socket) => socket,
                None => {
                    return Err(TopologyError::CpuMissingId {
                        cpu,
                        field: "physical_package_id",
                    })
                }
            };
            entries.push(CpuEntry {
                logical: cpu,
                numa_node,
                socket,
                core,
            });
        }
        Ok(CpuTopology { entries })
    }

    /// Reads the topology from the real sysfs mount: `/sys/devices/
    /// system/cpu/online`, `/sys/devices/system/node/node*/cpulist` and
    /// `/sys/devices/system/cpu/cpuN/topology/{core_id,
    /// physical_package_id}` (pure `std::fs`, upstream `7008148`).
    ///
    /// # Errors
    /// `io` errors for unreadable sysfs; a missing per-CPU `topology`
    /// directory is reported as a
    /// [`TopologyError::MissingCpuTopology`]-flavoured `NotFound` error,
    /// and construction problems surface as `InvalidData` errors whose
    /// payload is the underlying [`TopologyError`].
    pub fn from_sysfs() -> std::io::Result<CpuTopology> {
        CpuTopology::from_sysfs_root(Path::new("/sys"))
    }

    /// Testable variant of [`CpuTopology::from_sysfs`]: `sysfs` is the
    /// sysfs mount root (`from_sysfs` passes `/sys`), so a fixture tree
    /// can be walked without a real host.
    ///
    /// # Errors
    /// As [`CpuTopology::from_sysfs`].
    pub fn from_sysfs_root(sysfs: &Path) -> std::io::Result<CpuTopology> {
        let cpu_root = sysfs.join("devices/system/cpu");
        let online = std::fs::read_to_string(cpu_root.join("online"))?;
        let mut node_cpulists: Vec<(u32, String)> = Vec::new();
        let node_root = sysfs.join("devices/system/node");
        for entry in std::fs::read_dir(&node_root)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            let Some(num) = name.strip_prefix("node") else {
                continue;
            };
            let Ok(node) = num.parse::<u32>() else {
                continue;
            };
            let cpulist = std::fs::read_to_string(entry.path().join("cpulist"))?;
            node_cpulists.push((node, cpulist));
        }
        // read_dir order is arbitrary — keep the node table sorted.
        node_cpulists.sort_by_key(|(node, _)| *node);
        let mut core_ids: Vec<(u32, u32)> = Vec::new();
        let mut package_ids: Vec<(u32, u32)> = Vec::new();
        for cpu in parse_cpu_list(&online) {
            let topology_dir = cpu_root.join(format!("cpu{cpu}")).join("topology");
            let core_id = read_cpu_topology_u32(&topology_dir.join("core_id"), cpu)?;
            let package_id = read_cpu_topology_u32(&topology_dir.join("physical_package_id"), cpu)?;
            core_ids.push((cpu, core_id));
            package_ids.push((cpu, package_id));
        }
        let node_refs: Vec<(u32, &str)> = node_cpulists
            .iter()
            .map(|(node, list)| (*node, list.as_str()))
            .collect();
        CpuTopology::from_parts(&online, &node_refs, &core_ids, &package_ids)
            .map_err(std::io::Error::from)
    }

    /// The lowest logical CPU of each physical core, grouped by NUMA node
    /// (upstream `7008148`): node → ascending list of one representative
    /// logical CPU per physical core on that node.
    pub fn physical_core_cpus_by_numa(&self) -> BTreeMap<u32, Vec<u32>> {
        let mut lowest: BTreeMap<(u32, u32, u32), u32> = BTreeMap::new();
        for e in &self.entries {
            let key = (e.numa_node, e.socket, e.core);
            match lowest.get(&key) {
                Some(&cur) if cur <= e.logical => {}
                _ => {
                    lowest.insert(key, e.logical);
                }
            }
        }
        let mut per_node: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for ((node, _socket, _core), lo) in lowest {
            per_node.entry(node).or_default().push(lo);
        }
        for list in per_node.values_mut() {
            list.sort_unstable();
        }
        per_node
    }

    /// The NUMA nodes hosting `cpus`, deduplicated and ascending (upstream
    /// `7008148`). CPUs absent from the topology are ignored.
    pub fn numa_nodes_for_logical_cpus(&self, cpus: &[u32]) -> Vec<u32> {
        let wanted: BTreeSet<u32> = cpus.iter().copied().collect();
        let mut nodes: BTreeSet<u32> = BTreeSet::new();
        for e in &self.entries {
            if wanted.contains(&e.logical) {
                nodes.insert(e.numa_node);
            }
        }
        nodes.into_iter().collect()
    }

    /// The NUMA node of the PCI device `bus_id` (upstream `7008148`,
    /// `deep_cluster/topology/cpu.py::which_numa_pci` — the NVIDIA GPU
    /// path): reads `/sys/bus/pci/devices/<bus>/numa_node` and parses it
    /// with [`parse_numa_node`]. The kernel emits `-1` when it cannot
    /// associate a node; that value is surfaced as-is and the caller
    /// decides the fallback.
    ///
    /// Upstream additionally consults an Ascend board-layout table
    /// (`_BOARD_LAYOUT`) for NPU buses — **not ported** (no NPU backend;
    /// documented divergence).
    ///
    /// # Errors
    /// [`std::io::ErrorKind::InvalidInput`] (carrying
    /// [`TopologyError::InvalidBusId`]) for bus ids that cannot name a
    /// device directory; the underlying `io` error when sysfs cannot be
    /// read; [`std::io::ErrorKind::InvalidData`] (carrying
    /// [`TopologyError::MalformedSysfsValue`]) for unparsable contents.
    pub fn which_numa_pci(&self, bus_id: &str) -> std::io::Result<i32> {
        let bus = bus_id.trim();
        if bus.is_empty()
            || bus.contains('/')
            || bus.contains('\\')
            || bus.contains('\0')
            || bus == "."
            || bus == ".."
        {
            return Err(std::io::Error::from(TopologyError::InvalidBusId {
                bus_id: bus_id.to_string(),
            }));
        }
        let path = PathBuf::from(format!("/sys/bus/pci/devices/{bus}/numa_node"));
        let text = std::fs::read_to_string(&path)?;
        parse_numa_node(&text).ok_or_else(|| {
            std::io::Error::from(TopologyError::MalformedSysfsValue {
                path: path.display().to_string(),
                value: text.trim().to_string(),
            })
        })
    }

    /// The per-accelerator CPU partition for device `physical_index`,
    /// implementing exactly upstream `device_cpu_partition`
    /// (upstream `7008148`, `deep_cluster/topology/cpu.py`):
    ///
    /// * `quota, rem = divmod(physical_core_count, device_count)` —
    ///   upstream *asserts* `rem == 0`; this port returns
    ///   [`TopologyError::CoresNotDivisible`] instead;
    /// * cores are grouped by `(node, socket, core)` with a uniform SMT
    ///   width in `{1, 2}`;
    /// * the device's NUMA node's socket is located — a socket hosting
    ///   devices on multiple NUMA nodes, or an invalid device node, is an
    ///   error;
    /// * the device-local node's cores are split among the peers sharing
    ///   that node ([`split_cores`]); only if the quota is unmet does the
    ///   device spill into same-socket companion nodes; exactly `quota`
    ///   cores must end up assigned;
    /// * `primary_cpus` is the lowest logical CPU of each assigned
    ///   physical core, `sibling_cpus` the remaining SMT threads — both
    ///   filtered to `allowed` (an empty `allowed` means no restriction,
    ///   mirroring upstream's `allowed=None`).
    ///
    /// The device table here is the deep_cluster default: **one
    /// accelerator per CPU-bearing NUMA node** — device `i` is local to
    /// the `i`-th CPU-bearing node (ascending). Hosts with a richer
    /// layout (several GPUs per node, discovered from PCI bus ids via
    /// [`CpuTopology::which_numa_pci`]) pass the table to
    /// [`CpuTopology::device_cpu_partition_for_devices`].
    ///
    /// Applying the returned sets through `sched_setaffinity` /
    /// `set_mempolicy` is deferred to the caller (see the module docs).
    ///
    /// # Errors
    /// [`TopologyError`] as described above; never panics on input.
    pub fn device_cpu_partition(
        &self,
        physical_index: usize,
        allowed: &[u32],
    ) -> Result<DeviceCpuPartition, TopologyError> {
        // Default device table: one accelerator per CPU-bearing NUMA
        // node, in ascending node order.
        let mut device_nodes: Vec<u32> = self.entries.iter().map(|e| e.numa_node).collect();
        device_nodes.sort_unstable();
        device_nodes.dedup();
        self.device_cpu_partition_for_devices(physical_index, &device_nodes, allowed)
    }

    /// The general form of [`CpuTopology::device_cpu_partition`] for
    /// launchers that know each accelerator's NUMA node: `device_nodes`
    /// maps device index → NUMA node (the table upstream derives from the
    /// PCI bus ids). Every other step of the policy is identical.
    ///
    /// # Errors
    /// As [`CpuTopology::device_cpu_partition`], plus
    /// [`TopologyError::InvalidDeviceIndex`] / [`InvalidDeviceNode`](TopologyError::InvalidDeviceNode)
    /// for a bad device table entry.
    pub fn device_cpu_partition_for_devices(
        &self,
        physical_index: usize,
        device_nodes: &[u32],
        allowed: &[u32],
    ) -> Result<DeviceCpuPartition, TopologyError> {
        let device_count = device_nodes.len();
        if device_count == 0 {
            return Err(TopologyError::NoDevices);
        }

        // Group (node, socket, core) -> logical cpus (upstream's core
        // grouping), and the per-node physical-core lists ordered by
        // their lowest logical CPU (the same lists
        // `physical_core_cpus_by_numa` exposes).
        let mut groups: BTreeMap<(u32, u32, u32), Vec<u32>> = BTreeMap::new();
        for e in &self.entries {
            groups
                .entry((e.numa_node, e.socket, e.core))
                .or_default()
                .push(e.logical);
        }
        let mut widths: BTreeSet<usize> = BTreeSet::new();
        for logicals in groups.values_mut() {
            logicals.sort_unstable();
            widths.insert(logicals.len());
        }
        let physical_core_count = groups.len();
        let mut node_groups: BTreeMap<u32, Vec<Vec<u32>>> = BTreeMap::new();
        for ((node, _socket, _core), logicals) in &groups {
            node_groups.entry(*node).or_default().push(logicals.clone());
        }
        for lists in node_groups.values_mut() {
            lists.sort_by_key(|group| group[0]);
        }
        // node -> the sockets its CPUs live on (exactly one, or the
        // node's socket is ambiguous).
        let mut node_sockets: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for e in &self.entries {
            node_sockets
                .entry(e.numa_node)
                .or_default()
                .insert(e.socket);
        }

        // quota, rem = divmod(physical_core_count, device_count); the
        // upstream `assert rem == 0` is an error here.
        let quota = physical_core_count / device_count;
        if physical_core_count % device_count != 0 {
            return Err(TopologyError::CoresNotDivisible {
                physical_core_count,
                device_count,
            });
        }
        // Uniform SMT width in {1, 2}.
        if let Some(width) = widths.iter().next().copied() {
            if widths.len() != 1 || (width != 1 && width != 2) {
                return Err(TopologyError::UnsupportedSmtWidth {
                    widths: widths.into_iter().collect(),
                });
            }
        }

        // Locate the device's NUMA node's socket; the device node must be
        // part of the topology and every device on that socket must
        // share the device's own node.
        let device_node = match device_nodes.get(physical_index) {
            Some(&node) => node,
            None => {
                return Err(TopologyError::InvalidDeviceIndex {
                    physical_index,
                    device_count,
                })
            }
        };
        let local_groups = match node_groups.get(&device_node) {
            Some(groups) => groups,
            None => return Err(TopologyError::InvalidDeviceNode { node: device_node }),
        };
        let device_socket = socket_of_node(&node_sockets, device_node)?;
        let mut socket_device_nodes: BTreeSet<u32> = BTreeSet::new();
        for &node in device_nodes {
            let socket = socket_of_node(&node_sockets, node)?;
            if socket == device_socket {
                socket_device_nodes.insert(node);
            }
        }
        if socket_device_nodes.len() > 1 {
            return Err(TopologyError::SocketHasDevicesOnMultipleNodes {
                socket: device_socket,
                nodes: socket_device_nodes.into_iter().collect(),
            });
        }

        // Assign cores: first the device-local node's share among the
        // peers sharing that node, then — only if the quota is unmet —
        // the same-socket companion nodes (in ascending node order,
        // greedily; on hosts provisioned per the quota contract the
        // local split already meets the quota). Exactly `quota` cores
        // must be assigned.
        let peers: Vec<usize> = device_nodes
            .iter()
            .enumerate()
            .filter(|(_, &node)| node == device_node)
            .map(|(i, _)| i)
            .collect();
        let peer_rank = peers.iter().position(|&i| i == physical_index).ok_or(
            TopologyError::InvalidDeviceIndex {
                physical_index,
                device_count,
            },
        )?;
        let mut assigned: Vec<Vec<u32>> =
            split_cores(local_groups.as_slice(), peers.len(), peer_rank).to_vec();
        if assigned.len() > quota {
            assigned.truncate(quota);
        }
        if assigned.len() < quota {
            for (&node, lists) in &node_groups {
                if node == device_node || socket_of_node(&node_sockets, node)? != device_socket {
                    continue;
                }
                for group in lists {
                    if assigned.len() == quota {
                        break;
                    }
                    assigned.push(group.clone());
                }
                if assigned.len() == quota {
                    break;
                }
            }
        }
        if assigned.len() < quota {
            return Err(TopologyError::QuotaUnmet {
                physical_index,
                quota,
                assigned: assigned.len(),
            });
        }

        // primary = the lowest logical CPU of each assigned physical
        // core; siblings = the remaining SMT threads; both filtered to
        // the caller's allowed set.
        let mut primary_cpus: Vec<u32> = Vec::with_capacity(assigned.len());
        let mut sibling_cpus: Vec<u32> = Vec::new();
        for group in &assigned {
            primary_cpus.push(group[0]);
            sibling_cpus.extend_from_slice(&group[1..]);
        }
        if !allowed.is_empty() {
            let allowed_set: BTreeSet<u32> = allowed.iter().copied().collect();
            primary_cpus.retain(|cpu| allowed_set.contains(cpu));
            sibling_cpus.retain(|cpu| allowed_set.contains(cpu));
        }
        primary_cpus.sort_unstable();
        primary_cpus.dedup();
        sibling_cpus.sort_unstable();
        sibling_cpus.dedup();
        Ok(DeviceCpuPartition {
            primary_cpus,
            sibling_cpus,
        })
    }
}

/// The CPU sets one accelerator device should be pinned to (upstream
/// `7008148`, `deep_cluster/topology/cpu.py::device_cpu_partition`):
/// `primary_cpus` are the whole physical cores dedicated to the device
/// (one logical CPU each), `sibling_cpus` the remaining SMT threads of
/// those cores. Applying them via `sched_setaffinity` /
/// `set_mempolicy` is deferred (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCpuPartition {
    /// One (the lowest) logical CPU per assigned physical core.
    pub primary_cpus: Vec<u32>,
    /// The remaining SMT threads of the assigned physical cores.
    pub sibling_cpus: Vec<u32>,
}

/// Builds a logical-CPU → id map from `(cpu, id)` pairs, rejecting
/// contradictory duplicates (`core_id` / `physical_package_id` are
/// single-valued per CPU in sysfs).
fn keyed_id_map(
    pairs: &[(u32, u32)],
    field: &'static str,
) -> Result<BTreeMap<u32, u32>, TopologyError> {
    let mut map: BTreeMap<u32, u32> = BTreeMap::new();
    for &(cpu, val) in pairs {
        if let Some(&first) = map.get(&cpu) {
            if first != val {
                return Err(TopologyError::ConflictingId {
                    cpu,
                    field,
                    first,
                    second: val,
                });
            }
        }
        map.insert(cpu, val);
    }
    Ok(map)
}

/// The single socket of `node` (a NUMA node spanning sockets makes "the
/// device's NUMA node's socket" ill-defined).
fn socket_of_node(
    node_sockets: &BTreeMap<u32, BTreeSet<u32>>,
    node: u32,
) -> Result<u32, TopologyError> {
    let Some(sockets) = node_sockets.get(&node) else {
        return Err(TopologyError::InvalidDeviceNode { node });
    };
    let mut iter = sockets.iter().copied();
    match (iter.next(), iter.next()) {
        (Some(socket), None) => Ok(socket),
        (Some(_), Some(_)) => Err(TopologyError::NodeSpansSockets {
            node,
            sockets: sockets.iter().copied().collect(),
        }),
        _ => Err(TopologyError::InvalidDeviceNode { node }),
    }
}

/// Reads one per-CPU `topology` scalar, mapping a missing file to the
/// [`TopologyError::MissingCpuTopology`]-flavoured `NotFound` error.
fn read_cpu_topology_u32(path: &Path, cpu: u32) -> std::io::Result<u32> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(std::io::Error::from(TopologyError::MissingCpuTopology {
                cpu,
            }));
        }
        Err(e) => return Err(e),
    };
    text.trim().parse::<u32>().map_err(|_| {
        std::io::Error::from(TopologyError::MalformedSysfsValue {
            path: path.display().to_string(),
            value: text.trim().to_string(),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prop::prop;

    /// 2 sockets × 1 NUMA node × 2 physical cores × SMT-2 = 8 logical
    /// CPUs (a realistic two-socket sysfs snapshot).
    fn host_2s2n_smt2() -> CpuTopology {
        CpuTopology::from_parts(
            "0-7",
            &[(0u32, "0-3"), (1, "4-7")],
            &[
                (0u32, 0u32),
                (1, 0),
                (2, 1),
                (3, 1),
                (4, 0),
                (5, 0),
                (6, 1),
                (7, 1),
            ],
            &[
                (0u32, 0u32),
                (1, 0),
                (2, 0),
                (3, 0),
                (4, 1),
                (5, 1),
                (6, 1),
                (7, 1),
            ],
        )
        .unwrap()
    }

    /// One socket hosting node 0 (5 cores, SMT-1) and its companion
    /// node 1 (3 cores) — the companion-spill layout.
    fn host_spill() -> CpuTopology {
        CpuTopology::from_parts(
            "0-7",
            &[(0u32, "0-4"), (1, "5-7")],
            &[
                (0u32, 0u32),
                (1, 1),
                (2, 2),
                (3, 3),
                (4, 4),
                (5, 0),
                (6, 1),
                (7, 2),
            ],
            &[
                (0u32, 0u32),
                (1, 0),
                (2, 0),
                (3, 0),
                (4, 0),
                (5, 0),
                (6, 0),
                (7, 0),
            ],
        )
        .unwrap()
    }

    #[test]
    fn parse_cpu_list_range_lists() {
        assert_eq!(parse_cpu_list("0-3,8,10-11"), vec![0, 1, 2, 3, 8, 10, 11]);
        // Whitespace tolerated (sysfs emits newlines; shells add spaces).
        assert_eq!(
            parse_cpu_list(" 0 - 3 , 8 , 10-11\n"),
            vec![0, 1, 2, 3, 8, 10, 11]
        );
        assert_eq!(parse_cpu_list("0"), vec![0]);
        assert_eq!(parse_cpu_list("4294967295"), vec![u32::MAX]);
        // Empty (and whitespace-only) → empty.
        assert!(parse_cpu_list("").is_empty());
        assert!(parse_cpu_list("   ").is_empty());
        // Malformed or non-ascending lists → empty (never a panic).
        for bad in [
            "3-1", "1,1", "1,0", "0-3,2", "abc", "-1", "1-2-3", "0,,2", "0x1", "1.5", "",
        ] {
            assert!(parse_cpu_list(bad).is_empty(), "{bad:?}");
        }
        // Absurd ranges are rejected instead of allocating; a maximal
        // in-bounds range parses exactly at the cap.
        assert!(parse_cpu_list("0-4294967295").is_empty());
        assert_eq!(
            parse_cpu_list(&format!("0-{}", MAX_CPU_LIST as u32 - 1)).len(),
            MAX_CPU_LIST
        );
    }

    #[test]
    fn property_cpu_list_roundtrip() {
        prop("topology_cpu_list_roundtrip", 0x7008148, 150, |_i, rng| {
            let n = rng.uniform_usize(0, 24);
            let mut cpus: Vec<u32> = Vec::new();
            let mut next = rng.uniform_usize(0, 5) as u32;
            for _ in 0..n {
                cpus.push(next);
                next += 1 + rng.uniform_usize(0, 3) as u32;
            }
            // Format the strictly-ascending list back into sysfs ranges.
            let mut text = String::new();
            let mut i = 0;
            while i < cpus.len() {
                let mut j = i;
                while j + 1 < cpus.len() && cpus[j + 1] == cpus[j] + 1 {
                    j += 1;
                }
                if !text.is_empty() {
                    text.push(',');
                }
                if j > i {
                    text.push_str(&format!("{}-{}", cpus[i], cpus[j]));
                } else {
                    text.push_str(&cpus[i].to_string());
                }
                i = j + 1;
            }
            crate::ensure!(parse_cpu_list(&text) == cpus, Internal, "roundtrip {text}");
            Ok(())
        });
    }

    #[test]
    fn parse_numa_node_kernel_values() {
        assert_eq!(parse_numa_node("0"), Some(0));
        assert_eq!(parse_numa_node(" 2\n"), Some(2));
        // The kernel emits -1 when it cannot associate a node.
        assert_eq!(parse_numa_node("-1"), Some(-1));
        assert_eq!(parse_numa_node("3"), Some(3));
        assert_eq!(parse_numa_node(""), None);
        assert_eq!(parse_numa_node("none"), None);
        assert_eq!(parse_numa_node("9999999999"), None);
        assert_eq!(parse_numa_node("1.5"), None);
    }

    #[test]
    fn split_cores_even_and_remainder_splits() {
        let items: Vec<u32> = (0..12).collect();
        // 12 items over 3 shares: 4 each, consecutive.
        for (want, index) in [
            (&[0u32, 1, 2, 3][..], 0usize),
            (&[4u32, 5, 6, 7][..], 1usize),
            (&[8u32, 9, 10, 11][..], 2usize),
        ] {
            assert_eq!(split_cores(&items, 3, index), want, "index {index}");
        }
        // Remainder: 7 items over 4 shares → sizes 2, 2, 2, 1.
        let seven: Vec<u32> = (0..7).collect();
        assert_eq!(split_cores(&seven, 4, 0), &[0, 1]);
        assert_eq!(split_cores(&seven, 4, 1), &[2, 3]);
        assert_eq!(split_cores(&seven, 4, 2), &[4, 5]);
        assert_eq!(split_cores(&seven, 4, 3), &[6]);
        // One share: everything.
        assert_eq!(split_cores(&seven, 1, 0), &seven[..]);
        // Degenerate calls: empty, never a panic.
        assert!(split_cores::<u32>(&[], 3, 0).is_empty());
        assert!(split_cores(&seven, 0, 0).is_empty());
        assert!(split_cores(&seven, 3, 3).is_empty());
    }

    #[test]
    fn property_split_cores_partitions_exactly() {
        prop("topology_split_cores", 0x7008149, 150, |_i, rng| {
            let len = rng.uniform_usize(0, 40);
            let items: Vec<u32> = (0..len as u32).collect();
            let count = rng.uniform_usize(1, 8);
            let mut consumed = 0usize;
            for idx in 0..count {
                let part = split_cores(&items, count, idx);
                crate::ensure!(
                    part.len() <= len.div_ceil(count),
                    Internal,
                    "share {idx} not balanced"
                );
                crate::ensure!(
                    part.first() == items.get(consumed),
                    Internal,
                    "share {idx} not contiguous at {consumed}"
                );
                consumed += part.len();
            }
            crate::ensure!(consumed == len, Internal, "shares tile exactly");
            Ok(())
        });
    }

    #[test]
    fn from_parts_builds_sorted_entries_and_core_map() {
        let top = host_2s2n_smt2();
        let logicals: Vec<u32> = top.entries.iter().map(|e| e.logical).collect();
        assert_eq!(logicals, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            top.entries[0],
            CpuEntry {
                logical: 0,
                numa_node: 0,
                socket: 0,
                core: 0,
            }
        );
        assert_eq!(
            top.entries[7],
            CpuEntry {
                logical: 7,
                numa_node: 1,
                socket: 1,
                core: 1,
            }
        );
        // One representative logical CPU per physical core, grouped by
        // node, ascending.
        let cores = top.physical_core_cpus_by_numa();
        assert_eq!(cores.get(&0), Some(&vec![0, 2]));
        assert_eq!(cores.get(&1), Some(&vec![4, 6]));
        assert_eq!(cores.len(), 2);
    }

    #[test]
    fn from_parts_missing_cpu_from_numa_errors() {
        let err = CpuTopology::from_parts(
            "0-3",
            &[(0u32, "0-2")],
            &[(0u32, 0u32), (1, 0), (2, 1), (3, 1)],
            &[(0u32, 0u32), (1, 0), (2, 0), (3, 0)],
        )
        .unwrap_err();
        assert_eq!(err, TopologyError::CpuMissingFromNuma { cpu: 3 });
    }

    #[test]
    fn from_parts_rejects_inconsistent_values() {
        // Missing core_id / physical_package_id for an online CPU.
        let err = CpuTopology::from_parts(
            "0-1",
            &[(0u32, "0-1")],
            &[(0u32, 0u32)],
            &[(0u32, 0u32), (1, 0)],
        )
        .unwrap_err();
        assert_eq!(
            err,
            TopologyError::CpuMissingId {
                cpu: 1,
                field: "core_id",
            }
        );
        let err = CpuTopology::from_parts(
            "0-1",
            &[(0u32, "0-1")],
            &[(0u32, 0u32), (1, 0)],
            &[(0u32, 0u32)],
        )
        .unwrap_err();
        assert_eq!(
            err,
            TopologyError::CpuMissingId {
                cpu: 1,
                field: "physical_package_id",
            }
        );
        // Contradictory duplicate ids.
        let err = CpuTopology::from_parts(
            "0",
            &[(0u32, "0")],
            &[(0u32, 0u32), (0, 5)],
            &[(0u32, 0u32)],
        )
        .unwrap_err();
        assert_eq!(
            err,
            TopologyError::ConflictingId {
                cpu: 0,
                field: "core_id",
                first: 0,
                second: 5,
            }
        );
        // A CPU claimed by two NUMA nodes.
        let err = CpuTopology::from_parts(
            "0-3",
            &[(0u32, "0-3"), (1, "3")],
            &[(0u32, 0u32), (1, 0), (2, 1), (3, 1)],
            &[(0u32, 0u32), (1, 0), (2, 0), (3, 0)],
        )
        .unwrap_err();
        assert_eq!(
            err,
            TopologyError::CpuOnMultipleNuma {
                cpu: 3,
                first: 0,
                second: 1,
            }
        );
        // Identical duplicate rows are tolerated (sysfs rereads).
        assert!(CpuTopology::from_parts(
            "0",
            &[(0u32, "0"), (0, "0")],
            &[(0u32, 0u32), (0, 0)],
            &[(0u32, 0u32), (0, 0)],
        )
        .is_ok());
    }

    #[test]
    fn from_parts_ignores_offline_cpus() {
        // The node cpulist covers cpu 3, but `online` stops at 2 — the
        // offline CPU is dropped (mirrors sysfs, whose node lists include
        // offline CPUs).
        let top = CpuTopology::from_parts(
            "0-2",
            &[(0u32, "0-3")],
            &[(0u32, 0u32), (1, 0), (2, 1), (3, 1)],
            &[(0u32, 0u32), (1, 0), (2, 0), (3, 0)],
        )
        .unwrap();
        assert_eq!(top.entries.len(), 3);
        assert!(top.entries.iter().all(|e| e.logical <= 2));
        // Empty host.
        let empty = CpuTopology::from_parts("", &[], &[], &[]).unwrap();
        assert!(empty.entries.is_empty());
        assert!(empty.physical_core_cpus_by_numa().is_empty());
    }

    #[test]
    fn numa_nodes_for_logical_cpus_dedups_ascending() {
        let top = host_2s2n_smt2();
        assert_eq!(top.numa_nodes_for_logical_cpus(&[0, 4, 5]), vec![0, 1]);
        assert_eq!(top.numa_nodes_for_logical_cpus(&[0, 1, 2, 3]), vec![0]);
        assert_eq!(top.numa_nodes_for_logical_cpus(&[7]), vec![1]);
        // Duplicates in the query are fine; unknown cpus are ignored.
        assert_eq!(top.numa_nodes_for_logical_cpus(&[7, 7, 99]), vec![1]);
        assert!(top.numa_nodes_for_logical_cpus(&[]).is_empty());
        assert!(top.numa_nodes_for_logical_cpus(&[42]).is_empty());
    }

    #[test]
    fn device_partition_uniform_split_with_siblings() {
        let top = host_2s2n_smt2();
        // Default device table: one accelerator per CPU-bearing node →
        // quota = 4 physical cores / 2 devices = 2 each.
        let d0 = top.device_cpu_partition(0, &[]).unwrap();
        assert_eq!(d0.primary_cpus, vec![0, 2]);
        assert_eq!(d0.sibling_cpus, vec![1, 3]);
        let d1 = top.device_cpu_partition(1, &[]).unwrap();
        assert_eq!(d1.primary_cpus, vec![4, 6]);
        assert_eq!(d1.sibling_cpus, vec![5, 7]);
    }

    #[test]
    fn device_partition_filters_to_allowed() {
        let top = host_2s2n_smt2();
        // The launcher already restricted this process: only cpus
        // 0, 1, 4 survive the filter.
        let d0 = top.device_cpu_partition(0, &[0, 1, 4]).unwrap();
        assert_eq!(d0.primary_cpus, vec![0]);
        assert_eq!(d0.sibling_cpus, vec![1]);
        // An empty allowed set is no restriction (upstream
        // `allowed=None`).
        let d0 = top.device_cpu_partition(0, &[]).unwrap();
        assert_eq!(d0.primary_cpus, vec![0, 2]);
        assert_eq!(d0.sibling_cpus, vec![1, 3]);
    }

    #[test]
    fn device_partition_quota_remainder_errors() {
        // 5 physical cores over the default 2 devices: upstream asserts
        // rem == 0 — this port returns the error.
        let top = CpuTopology::from_parts(
            "0-4",
            &[(0u32, "0-2"), (1, "3-4")],
            &[(0u32, 0u32), (1, 1), (2, 2), (3, 0), (4, 1)],
            &[(0u32, 0u32), (1, 0), (2, 0), (3, 1), (4, 1)],
        )
        .unwrap();
        assert_eq!(
            top.device_cpu_partition(0, &[]),
            Err(TopologyError::CoresNotDivisible {
                physical_core_count: 5,
                device_count: 2,
            })
        );
        // An empty device table is reported, not divided by zero.
        let empty = CpuTopology::from_parts("", &[], &[], &[]).unwrap();
        assert_eq!(
            empty.device_cpu_partition(0, &[]),
            Err(TopologyError::NoDevices)
        );
    }

    #[test]
    fn device_partition_socket_multiple_numa_errors() {
        // One socket hosting two CPU-bearing nodes: with the default
        // one-device-per-node table both devices sit on the socket, on
        // different NUMA nodes — upstream rejects that.
        let top = CpuTopology::from_parts(
            "0-7",
            &[(0u32, "0-3"), (1, "4-7")],
            &[
                (0u32, 0u32),
                (1, 1),
                (2, 2),
                (3, 3),
                (4, 0),
                (5, 1),
                (6, 2),
                (7, 3),
            ],
            &[
                (0u32, 0u32),
                (1, 0),
                (2, 0),
                (3, 0),
                (4, 0),
                (5, 0),
                (6, 0),
                (7, 0),
            ],
        )
        .unwrap();
        for index in 0..2 {
            assert_eq!(
                top.device_cpu_partition(index, &[]),
                Err(TopologyError::SocketHasDevicesOnMultipleNodes {
                    socket: 0,
                    nodes: vec![0, 1],
                })
            );
        }
    }

    #[test]
    fn device_partition_smt_width_errors() {
        // A 3-thread core (SMT-3) and a mixed SMT-1/SMT-2 host are both
        // rejected — upstream requires a uniform width in {1, 2}.
        let smt3 = CpuTopology::from_parts(
            "0-3",
            &[(0u32, "0-3")],
            &[(0u32, 0u32), (1, 0), (2, 0), (3, 1)],
            &[(0u32, 0u32), (1, 0), (2, 0), (3, 0)],
        )
        .unwrap();
        assert_eq!(
            smt3.device_cpu_partition(0, &[]),
            Err(TopologyError::UnsupportedSmtWidth { widths: vec![1, 3] })
        );
        let mixed = CpuTopology::from_parts(
            "0-3",
            &[(0u32, "0-3")],
            &[(0u32, 0u32), (1, 0), (2, 1), (3, 2)],
            &[(0u32, 0u32), (1, 0), (2, 0), (3, 0)],
        )
        .unwrap();
        assert_eq!(
            mixed.device_cpu_partition(0, &[]),
            Err(TopologyError::UnsupportedSmtWidth { widths: vec![1, 2] })
        );
    }

    #[test]
    fn device_partition_invalid_index_and_node() {
        let top = host_2s2n_smt2();
        assert_eq!(
            top.device_cpu_partition(5, &[]),
            Err(TopologyError::InvalidDeviceIndex {
                physical_index: 5,
                device_count: 2,
            })
        );
        // A device claiming a CPU-less node.
        assert_eq!(
            top.device_cpu_partition_for_devices(1, &[0, 9], &[]),
            Err(TopologyError::InvalidDeviceNode { node: 9 })
        );
    }

    #[test]
    fn device_partition_companion_spill_and_peer_remainder() {
        // Four devices share node 0 (5 cores); node 1 (3 cores) is the
        // same-socket companion. quota = 8 cores / 4 devices = 2, and
        // split_cores hands out sizes 2, 1, 1, 1 locally — the devices
        // whose local share is short spill into the companion node,
        // greedily from its lowest core.
        let top = host_spill();
        let table = [0u32, 0, 0, 0];
        let d0 = top
            .device_cpu_partition_for_devices(0, &table, &[])
            .unwrap();
        assert_eq!(d0.primary_cpus, vec![0, 1]);
        assert!(d0.sibling_cpus.is_empty());
        let d1 = top
            .device_cpu_partition_for_devices(1, &table, &[])
            .unwrap();
        assert_eq!(d1.primary_cpus, vec![2, 5]);
        let d2 = top
            .device_cpu_partition_for_devices(2, &table, &[])
            .unwrap();
        assert_eq!(d2.primary_cpus, vec![3, 5]);
        let d3 = top
            .device_cpu_partition_for_devices(3, &table, &[])
            .unwrap();
        assert_eq!(d3.primary_cpus, vec![4, 5]);
        // SMT-2 companions spill siblings too.
        let smt2_spill = CpuTopology::from_parts(
            "0-7",
            &[(0u32, "0-3"), (1, "4-7")],
            &[
                (0u32, 0u32),
                (1, 0),
                (2, 1),
                (3, 1),
                (4, 0),
                (5, 0),
                (6, 1),
                (7, 1),
            ],
            &[
                (0u32, 1u32),
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (6, 1),
                (7, 1),
            ],
        )
        .unwrap();
        // Node 0 holds 2 cores, node 1 (same socket) another 2; four
        // devices on node 0 → quota 1, local shares 1, 1, 0, 0 → the
        // last two spill into the companion.
        let t = [0u32, 0, 0, 0];
        assert_eq!(
            smt2_spill
                .device_cpu_partition_for_devices(0, &t, &[])
                .unwrap()
                .primary_cpus,
            vec![0]
        );
        assert_eq!(
            smt2_spill
                .device_cpu_partition_for_devices(2, &t, &[])
                .unwrap()
                .primary_cpus,
            vec![4]
        );
        assert_eq!(
            smt2_spill
                .device_cpu_partition_for_devices(2, &t, &[])
                .unwrap()
                .sibling_cpus,
            vec![5]
        );
    }

    #[test]
    fn device_partition_requires_exactly_quota() {
        // A device whose local share exceeds the quota keeps exactly the
        // quota (upstream: "require exactly quota cores assigned"), and a
        // device that cannot reach the quota errors.
        let top = CpuTopology::from_parts(
            "0-11",
            &[(0u32, "0-9"), (1, "10-11")],
            &[
                (0u32, 0u32),
                (1, 1),
                (2, 2),
                (3, 3),
                (4, 4),
                (5, 5),
                (6, 6),
                (7, 7),
                (8, 8),
                (9, 9),
                (10, 0),
                (11, 1),
            ],
            &[
                (0u32, 0u32),
                (1, 0),
                (2, 0),
                (3, 0),
                (4, 0),
                (5, 0),
                (6, 0),
                (7, 0),
                (8, 0),
                (9, 0),
                (10, 1),
                (11, 1),
            ],
        )
        .unwrap();
        // 12 physical cores over 3 devices → quota 4. Devices 0 and 1
        // share node 0 (10 cores): split gives 5 each — truncated to 4.
        let table = [0u32, 0, 1];
        let d0 = top
            .device_cpu_partition_for_devices(0, &table, &[])
            .unwrap();
        assert_eq!(d0.primary_cpus, vec![0, 1, 2, 3]);
        let d1 = top
            .device_cpu_partition_for_devices(1, &table, &[])
            .unwrap();
        assert_eq!(d1.primary_cpus, vec![5, 6, 7, 8]);
        // Two devices, both pinned to the small node 1 (2 cores) with no
        // same-socket companions: quota 6 cannot be met — each device's
        // local share is one core (split over the two peers).
        let starved = [1u32, 1];
        assert_eq!(
            top.device_cpu_partition_for_devices(0, &starved, &[]),
            Err(TopologyError::QuotaUnmet {
                physical_index: 0,
                quota: 6,
                assigned: 1,
            })
        );
    }

    /// A unique-per-process temp dir for sysfs fixture trees.
    fn fixture_root(tag: &str) -> PathBuf {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "deepinfer-topology-{}-{tag}-{}",
            std::process::id(),
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(path: &Path, text: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn from_sysfs_root_reads_a_realistic_fixture_tree() {
        let root = fixture_root("ok");
        write(&root.join("devices/system/cpu/online"), "0-3\n");
        write(&root.join("devices/system/node/node0/cpulist"), "0-1\n");
        write(&root.join("devices/system/node/node1/cpulist"), "2-3\n");
        // A non-node directory must be skipped.
        write(
            &root.join("devices/system/node/unparsable/placeholder"),
            "\n",
        );
        for (cpu, core, pkg) in [(0u32, 0u32, 0u32), (1, 1, 0), (2, 0, 1), (3, 1, 1)] {
            let top = root.join(format!("devices/system/cpu/cpu{cpu}/topology"));
            write(&top.join("core_id"), &format!("{core}\n"));
            write(&top.join("physical_package_id"), &format!("{pkg}\n"));
        }
        let got = CpuTopology::from_sysfs_root(&root).unwrap();
        let want = CpuTopology::from_parts(
            "0-3",
            &[(0u32, "0-1"), (1, "2-3")],
            &[(0u32, 0u32), (1, 1), (2, 0), (3, 1)],
            &[(0u32, 0u32), (1, 0), (2, 1), (3, 1)],
        )
        .unwrap();
        assert_eq!(got, want);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn from_sysfs_root_maps_missing_topology_dir() {
        let root = fixture_root("missing");
        write(&root.join("devices/system/cpu/online"), "0-1\n");
        write(&root.join("devices/system/node/node0/cpulist"), "0-1\n");
        // cpu0 has its topology files; cpu1 does not.
        let top = root.join("devices/system/cpu/cpu0/topology");
        write(&top.join("core_id"), "0\n");
        write(&top.join("physical_package_id"), "0\n");
        let err = CpuTopology::from_sysfs_root(&root).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        let payload = err
            .get_ref()
            .and_then(|e| e.downcast_ref::<TopologyError>())
            .cloned();
        assert_eq!(payload, Some(TopologyError::MissingCpuTopology { cpu: 1 }));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn from_sysfs_root_maps_malformed_scalars() {
        let root = fixture_root("malformed");
        write(&root.join("devices/system/cpu/online"), "0\n");
        write(&root.join("devices/system/node/node0/cpulist"), "0\n");
        let top = root.join("devices/system/cpu/cpu0/topology");
        write(&top.join("core_id"), "not-a-number\n");
        write(&top.join("physical_package_id"), "0\n");
        let err = CpuTopology::from_sysfs_root(&root).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("not-a-number"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn from_sysfs_is_consistent_when_sysfs_is_present() {
        // Host smoke test: with a real sysfs the topology parses and is
        // self-consistent; inside containers (no sysfs) an io error is
        // reported — never a panic.
        match CpuTopology::from_sysfs() {
            Ok(top) => {
                assert!(!top.entries.is_empty());
                for pair in top.entries.windows(2) {
                    assert!(pair[0].logical < pair[1].logical, "ascending entries");
                }
                let cores = top.physical_core_cpus_by_numa();
                let nodes: BTreeSet<u32> = top.entries.iter().map(|e| e.numa_node).collect();
                assert_eq!(
                    cores.keys().copied().collect::<Vec<u32>>(),
                    nodes.into_iter().collect::<Vec<u32>>()
                );
                for node in cores.keys() {
                    assert!(!cores[node].is_empty());
                }
            }
            Err(e) => assert!(!e.to_string().is_empty()),
        }
    }

    #[test]
    fn which_numa_pci_guards_and_reads() {
        let top = host_2s2n_smt2();
        // The bus id names a directory under /sys/bus/pci/devices, so
        // anything that could escape the sysfs root is rejected up front.
        for bad in [
            "",
            "   ",
            "..",
            ".",
            "a/b",
            "x\\y",
            "0000:00:00.0/../../etc",
        ] {
            let err = top.which_numa_pci(bad).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{bad:?}");
        }
        // A well-formed bus id resolves through sysfs or reports the io
        // error — deterministically, never a panic.
        match top.which_numa_pci("0000:00:00.0") {
            Ok(node) => assert!(node >= -1),
            Err(e) => {
                assert_eq!(
                    e.kind(),
                    std::io::ErrorKind::NotFound,
                    "unexpected error {e}"
                );
            }
        }
    }
}
