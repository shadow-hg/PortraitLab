# Third-Party Licenses

PortraitLab bundles curated Lightroom `.xmp` color presets under the MIT terms below. These licenses apply to the presets.

The Windows release archive includes `DEPENDENCIES.txt` with the Rust dependency list, upstream links and license notices, plus the unmodified source archives for `rawler` (LGPL-2.1) and `option-ext` (MPL-2.0) under `sources/`. The embedded sRGB ICC profile is the Little CMS built-in sRGB profile (“No copyright, use freely”).

To rebuild with a modified RAW decoder, download the matching [PortraitLab source](https://github.com/shadow-hg/PortraitLab/releases), unpack the `rawler` archive, and add a `[patch.crates-io]` section to `native/Cargo.toml` with `rawler = { path = "path/to/rawler-0.8.0" }`. From `native`, run `cargo build --release` with the Windows MSVC toolchain. Cargo updates the local lockfile for this path override.

## 1. EmulsionPresets
- Source: https://github.com/peva3/EmulsionPresets
- License: MIT License
- Copyright (c) 2026 peva3

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## 2. lrpresets
- Source: https://github.com/9bic/lrpresets
- License: MIT License
- Copyright (c) 2016 9bic

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
