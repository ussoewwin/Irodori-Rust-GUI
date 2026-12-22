fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "Irodori-Rust-GUI");
        res.set("FileDescription", "Irodori-Rust-GUI");
        res.set("OriginalFilename", "irodori-rust.exe");
        res.set("LegalCopyright", "MIT License");
        if let Err(e) = res.compile() {
            panic!("failed to compile Windows resources: {e}");
        }
    }
}
