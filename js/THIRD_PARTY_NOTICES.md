# JavaScript inference attribution

The reference DSP (`spectral.js`, `mel.js`, `frames.js`, `peaks.js`) was extracted
without changing its numerical operations from the MIT-licensed audiorective
implementation, commit `399872077ae2800f98a53885e8662cb24c38da12`:
https://github.com/rytho-ai/audiorective/tree/399872077ae2800f98a53885e8662cb24c38da12/packages/analysis/src

Copyright (c) 2026 audiorective

The model and reference algorithms are Beat This! by Francesco Foscarin,
Jan Schlüter and Gerhard Widmer, Institute of Computational Perception,
Johannes Kepler University Linz. See the repository LICENSE and README citation.
This entry uses the upstream minimal peak picker; the native Python package's
DBN default is unchanged and is not implemented by this JS entry.

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
