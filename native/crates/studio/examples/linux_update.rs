//! Installs a local package over the copy this program was installed as, exactly as the app does
//! after a download: `linux_update PACKAGE`. Used by `packaging/linux/test_update.sh`, which
//! installs this program under the name `modeldive`.
fn main() {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("modeldive 0.0.1 (update test)");
        return;
    }
    let Some(package) = std::env::args().nth(1) else {
        // Started without arguments, as the app is after an update.
        std::thread::sleep(std::time::Duration::from_secs(8));
        return;
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    println!("installed as {:?}", modeldive_studio::updater::linux::kind());
    match modeldive_studio::updater::install_and_restart(std::path::Path::new(&package)) {
        Ok(done) => println!("{done:?}"),
        Err(e) => {
            println!("refused: {e}");
            std::process::exit(1);
        }
    }
}
