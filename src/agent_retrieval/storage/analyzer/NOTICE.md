# Third-party notices for the storage analyzers

## SAG-Benchmark (SAG2)

`sag2_v1.py` and the word list in `stopwords_sag2_v1.txt` are derived from SAG-Benchmark
(`sag2/scripts/sag2.py`, lines 40-49 and 58-89: the tokenizer and its stopwords), ported with
the same semantics. `compact_json` (lines 65-66, inside that range) is not carried over because
nothing here serializes to JSON.

- Repository: <https://github.com/Zleap-AI/SAG-Benchmark>
- Commit read: `bb7f82751ba1576219f9d9ebd021128603d130c3` (2026-10-19)
- License: MIT

```
MIT License

Copyright (c) 2026 Zleap Team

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
```

## jieba

Called at run time as an ordinary dependency (`jieba` 0.42.1, MIT); no code is copied from it.

## regex

Called at run time as an ordinary dependency (`regex`, Apache-2.0); no code is copied from it.
