fn main() {
    // `calcinator` is an async agent harness; run it on a multi-thread tokio runtime
    // so streaming tool calls can proceed concurrently.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build tokio runtime");

    let result = rt.block_on(calcinator::run());
    if let Err(err) = result {
        eprintln!("calcinator: {err:?}");
        std::process::exit(1);
    }
}
