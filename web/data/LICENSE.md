# Scans

| file | subject | modality |
|---|---|---|
| `sub-stroke0188_ses-01_cta.nii.gz` | 0188 | CT angiography |
| `sub-stroke0188_ses-01_ncct.nii.gz` | 0188 | non-contrast CT |
| `sub-stroke0189_ses-01_cta.nii.gz` | 0189 | CT angiography |
| `sub-stroke0189_ses-01_ncct.nii.gz` | 0189 | non-contrast CT |

Source: ISLES'24 training set, <https://zenodo.org/records/17652035>, `raw_data/`.
Files are unmodified, extracted with `tools/fetch_isles.py`.

License: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
These files are not covered by the rest of the repository's licensing:
credit ISLES'24, no commercial use, and share derivatives under the same license.

## Label maps

`*_labels.nii.gz` are derived from the scans above (see the README's Labels section and
`tools/m1/`), so they carry the same CC BY-NC-SA 4.0 terms. They are a visualisation aid,
not a clinical annotation.
