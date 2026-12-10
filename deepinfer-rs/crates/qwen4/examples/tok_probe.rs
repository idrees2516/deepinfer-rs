//! Debug the tokenizer.json loader.
use deepinfer_qwen4::tokenizer::Qwen4Tokenizer;

fn main() -> deepinfer_core::Result<()> {
    let t = Qwen4Tokenizer::from_tokenizer_json(
        std::path::Path::new("/tmp/my-project/models/lamq/tokenizer.json"),
        248_044,
    )?;
    println!("vocab {}", t.vocab_size());
    println!("specials: {:?}", t.specials_head());
    let ids = t.encode("Give three tips.")?;
    println!("encode -> {} ids: {:?}", ids.len(), ids);
    let (txt, chat) = t.chat_prompt("Hello");
    println!("chat prompt {} ids, text head: {:?}", chat.len(), &txt[..txt.len().min(60)]);
    Ok(())
}
