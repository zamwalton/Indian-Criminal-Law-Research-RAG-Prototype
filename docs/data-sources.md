# Data sources and corpus rules

The project starts with the following official act PDFs hosted by the Ministry of Home Affairs. The Ministry's [New Criminal Laws page](https://www.mha.gov.in/judicial-wing-division) lists all three downloadable Gazette copies. India Code records remain an alternate official source. These are source links only; source files are not bundled in this repository. Record the retrieval date and checksum, and inspect the PDF text before indexing.

| Dataset key | Source | Notes |
|---|---|---|
| `bns-2023` | [Bharatiya Nyaya Sanhita, 2023, MHA PDF](https://www.mha.gov.in/files/documents/250883_english01042024.pdf) | Act 45 of 2023 Gazette copy. Track commencement notification; verify section 106(2) separately. |
| `bnss-2023` | [Bharatiya Nagarik Suraksha Sanhita, 2023, MHA PDF](https://www.mha.gov.in/files/documents/250884_2english_01042024.pdf) | Act 46 of 2023 Gazette copy. Check extent, commencement, state notifications, amendments, and savings provisions. |
| `bsa-2023` | [Bharatiya Sakshya Adhiniyam, 2023, MHA PDF](https://www.mha.gov.in/files/documents/250882_english_01042024_0.pdf) | Act 47 of 2023 Gazette copy. Check for later amendments separately. |

Official update and case-law sources:

- [e-Gazette of India](https://egazette.gov.in/) for commencement and amendment notifications.
- [Supreme Court of India judgments portal](https://www.sci.gov.in/judgements/) for the manually selected court judgments.
- [India Code search](https://www.indiacode.nic.in/indiacode/handle/123456789/1362/simple-search?filter_value_1=Home+Affairs&filter_type_1=equals&filter_field_1=ministry) to find current official act records.

## Initial manual collection checklist

1. Save the unmodified official file under `data/raw/`.
2. Add a row to `data/manifest.csv`; use the example file as the schema.
3. Record the PDF's act/version date, official URL, access date, and SHA-256 value.
4. Check whether text is selectable; if it is scanned or garbled, mark it for reviewed OCR rather than indexing bad text.
5. For every judgment, record the statutes interpreted and tag older-code cases as legacy authorities.
6. Exclude reporter headnotes, commercial annotations, and any third-party content unless separate permission is established.

## New-checkout and local collection status

The repository includes the manifest and official source links, but raw PDFs are intentionally excluded from Git. A new checkout must download and review each source separately, then save it at the `source_file` path in `data/manifest.csv` (normally under `data/raw/`). The starter manifest lists the BNS, BNSS, and BSA Gazette copies; verify each source's version, commencement, and later amendments before relying on it. The pipeline does not fetch PDFs automatically. Record retrieval dates and checksums in the manifest after downloading.
