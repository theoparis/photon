use anyhow::Result;
use lm_loader::Gguf;
use photon_convert::{GgufSummary, bundle_from_json, bundle_summary, convert_gguf};
use photon_lm::bundle::PhotonBundle;

const USAGE: &str = "\
usage:
  photon-convert inspect <model.gguf>
  photon-convert convert <model.gguf> <out.json|out.photon>
  photon-convert bundle <bundle.json|bundle.photon>";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, input] if cmd == "inspect" => {
            let gguf = Gguf::open(input)?;
            print!("{}", GgufSummary::from_gguf(&gguf).to_text());
            Ok(())
        }
        [cmd, input, output] if cmd == "convert" => {
            let gguf = Gguf::open(input)?;
            let conversion = convert_gguf(&gguf)?;
            let bundle = &conversion.bundle;
            if output.ends_with(".json") {
                std::fs::write(output, serde_json::to_string_pretty(bundle)?)?;
            } else {
                std::fs::write(output, bundle.to_bytes())?;
            }
            if let Some(tokenizer) = &conversion.tokenizer {
                let path = format!("{output}.tokenizer.json");
                std::fs::write(&path, serde_json::to_string_pretty(tokenizer)?)?;
                println!(
                    "wrote tokenizer ({} tokens) to {path}",
                    tokenizer.tokens.len()
                );
            }
            println!(
                "wrote {} tensors ({} imported, {} skipped) to {output}",
                bundle.tensors.len(),
                conversion.imported.len(),
                conversion.skipped.len()
            );
            if conversion.is_partial() {
                if conversion.complete {
                    println!(
                        "note: partial source import; PHOTON bundle is complete with warm-started hierarchical weights"
                    );
                } else {
                    println!(
                        "note: partial import; unmapped PHOTON weights stay randomly initialized"
                    );
                }
            }
            Ok(())
        }
        [cmd, input] if cmd == "bundle" => {
            let bytes = std::fs::read(input)?;
            let bundle = if input.ends_with(".json") {
                bundle_from_json(std::str::from_utf8(&bytes)?)?
            } else {
                PhotonBundle::from_bytes(&bytes)?
            };
            print!("{}", bundle_summary(&bundle));
            Ok(())
        }
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2)
        }
    }
}
