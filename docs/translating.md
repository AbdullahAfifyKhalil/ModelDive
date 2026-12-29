# Translate ModelDive

You do not need to be a programmer. A language is **one text file**. Write the file, start ModelDive
again, and the app speaks your language.

## Add a language in 3 steps

You need the code of your language: two or three small letters, such as `sw` for Swahili or `fil` for
Filipino ([list of codes](https://en.wikipedia.org/wiki/List_of_ISO_639_language_codes)). For a
language as it is spoken in one country, add the country: `pt-PT`.

The commands below are typed in a terminal (Terminal on a Mac or Linux, PowerShell on Windows).
If a Mac answers "command not found", type this instead of `modeldive`:
`/Applications/ModelDive.app/Contents/MacOS/modeldive`.

**1. Make the file.** Give the name your language has for itself:

```sh
modeldive lang new sw --name "Kiswahili"
```

ModelDive writes a file with every English text and says where it is. Two things you can add:

- `--rtl` if your language is written from right to left;
- `--from pt` to start from the translations of a language that is close to yours.

**2. Translate.** Open the file in any text editor. Each line is an English text, then a tab, then
the place for yours:

```text
Settings	Mipangilio
{} of {}	{} kati ya {}
```

The texts people see most are at the top. You do not have to finish: what you leave empty is shown in
English.

**3. See it.** Close ModelDive, start it again, and choose your language in **Settings → Language**.
Do this often: a text that looks right in the file can be too long for its button.

No need to build anything. Your file is in the `lang` folder of ModelDive's settings
(`modeldive lang list` shows where). Someone who gives you a file such as `sw.tsv` can tell you to put
it there too.

## Check it

```sh
modeldive lang check sw
```

It shows mistakes to repair, with their line, and what is still missing. "Look at" is only a hint:
a name such as *GGUF* is right when it is the same as the English.

## Send it

1. On [GitHub](https://github.com/AbdullahAfifyKhalil/ModelDive), put your file in the folder
   `native/crates/studio/assets/lang/` (**Add file → Upload files**) and open a pull request. Nothing
   else has to change.
2. Not used to GitHub? Open a
   [Translation issue](https://github.com/AbdullahAfifyKhalil/ModelDive/issues/new?template=translation.yml)
   and attach the file.

A file that is only started is welcome. It is part of the app from the next release, and others can
go on with it.

## Improve a language that is there

Write a file with **only the lines you want to change**, named after the language (`de.tsv`), in the
same `lang` folder. It needs no lines at the top:

```text
Settings	Optionen
```

Start ModelDive again to see it. Then send those lines in an issue, or change them in
`native/crates/studio/assets/lang/de.tsv` and open a pull request.

## How to write

- **Write what a person who speaks your language would say.** Read the English, understand it, close
  your eyes, and say it. Do not follow it word for word. If a sentence sounds translated, write it
  again.
- **Use the words your readers know.** Where people in the field say the English word (*token*,
  *prompt*), use it. Where your language has a good word of its own, use that. Choose once, and keep
  the same word everywhere.
- **Formal or informal: choose one** (*du* or *Sie*, *tú* or *usted*) and keep it in every line. If
  you can, ask no one's gender: "Saved" is better than "You have saved" where the verb would need it.
- **Buttons are short.** Use the form that apps in your language use for buttons (*Save* is
  "Speichern", not "Speichere").
- **Keep as they are**: names of models and companies (*Llama*, *Hugging Face*), file types (*GGUF*),
  code, commands, keys (`⌘K`), and links.
- **Punctuation is yours**: your quotation marks, your comma, your spaces. If the English begins or
  ends with a space, keep that space: another text is joined there.

### `{}` and `\n`

`{}` is a place for a value: a number, a name, a file. Keep every one. If your language needs them in
another order, number them: `{1}` is the first value of the English, `{2}` the second.

```text
{} of {}	{2} içinden {1}
```

`\n` starts a new line. Keep it where the text should break.

### One and many

The app puts any number in `{}`, and there is one text for all of them. If your language has several
plural forms, write the sentence so that the number does not change the word: "Files: {}" instead
of "{} files". The same helps when the word around a name would need its gender or its case:
"Model: {}" instead of "the {}".

## The lines at the top

They describe the language. Only the name is needed.

```text
#! name = العربية
#! direction = rtl
#! speech = ar-SA
#! digits = arabic-indic
#! decimal = ٫
#! thousands = ٬
#! order = 4
#! status = complete
```

| Line | What it says | If you leave it out |
|---|---|---|
| `name` | The language's name for itself. | It is needed. |
| `direction` | `ltr` (left to right) or `rtl` (right to left; the whole window is mirrored). | `ltr` |
| `speech` | The voice that reads aloud, with its country: `sw-KE`. | the code |
| `digits` | The digits numbers are written with: `western` (0–9), `arabic-indic`, `persian`, `devanagari`, `bengali`, `gurmukhi`, `gujarati`, `odia`, `tamil`, `telugu`, `kannada`, `malayalam`, `thai`, `lao`, `tibetan`, `myanmar` or `khmer`. Choose what apps in your language show. | `western` |
| `decimal` | The mark before decimals. Used only with digits other than `western`. | `.` |
| `thousands` | The mark between thousands, or the word `space`. With `western` digits it is used in the spoken lessons. | `,` |
| `order` | The place in the list of languages. | at the end |
| `status` | `started`, or `complete` when every text is translated. A complete language has to stay complete: ModelDive's tests ask for every new text in it. | `started` |

Lines that begin with `# ` are notes, for you and for others.

## Where a native speaker can help most

Every table was read line by line, but not by native speakers. These are the choices most worth your
eyes. If you would say it another way, change it everywhere it is used and open a pull request.

| Language | Look first at |
|---|---|
| Arabic | missense and nonsense (مغلِّطة، هرائية), splicing (التضفير), restriction site (موقع قطع), Dive (غوص), loss landscape (تضاريس الخسارة) |
| Bengali | training (ট্রেনিং or প্রশিক্ষণ), sequence (সিকোয়েন্স or অনুক্রম), Undo |
| Chinese, Japanese, Korean | how many machine-learning words stay in English |
| Hebrew | features (מאפיינים or תכונות), Dive (צלילה), restriction site (אתר הגבלה), headset (משקפיים) |
| Hindi | export and import (एक्सपोर्ट or निर्यात), view (व्यू or दृश्य), replication (प्रतिकृतियन) |
| Indonesian | live or langsung, lapisan or layer, messenger RNA (RNA duta), the names of the bases |
| Malay | splicing (Penghiris-cantuman RNA), missense and nonsense (salah erti, tanpa erti), attention |
| Persian | missense (دگرمعنا), codon (کدون or رمزه), splicing (پیرایش), Dive (شیرجه) |
| Russian, Ukrainian | seeing the room (Сквозной вид, Наскрізний вигляд), steering (стиринг) |
| Thai | the words of biology, and steer left in English |
| Turkish | attention head (kafa), prompt (istem), embedding (gömme), missense and nonsense |
| Urdu | missense and nonsense, cap (کیپ), the double forms سکتا/سکتی |
| Vietnamese | Model Zoo (Bộ sưu tập mô hình), how many machine-learning words stay in English |
