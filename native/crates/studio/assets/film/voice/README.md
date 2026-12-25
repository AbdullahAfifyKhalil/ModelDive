Recorded narration for the intro film: `<language code>/01.adpcm` to `19.adpcm`, one file for each
line of `src/shell/film/script.rs`, in order. All 19 or none: with none, the film uses the voice of
the operating system, or music and captions.

`modeldive film --script --lang en` prints the lines. `modeldive film --voice-in FOLDER --voice-out
FOLDER` turns `01.wav` to `19.wav` into these files (the two
lists are recorded in six parts, `10-1.wav` to `10-6.wav`). Use only voices whose licence allows it. The
output of the macOS `say` command may not be shipped.
