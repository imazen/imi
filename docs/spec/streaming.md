# Writing an image index

[Format guide](../../SPEC.md)

## Unit index for streaming writers (2026-10-11)

Choose the [directory placement](../../SPEC_V4.md#6-one-index-schema-including-model-definitions)
immediately after setup. A file has at most one directory.

| If the writer… | Choose | What to write |
|---|---|---|
| Needs no index | 0, none | Write the objects directly after the placement byte. |
| Cannot seek back | 1, tail | Save entries as you write the objects. Finish with a `uIDX` chunk at the very end of the file. |
| Can seek back and reserve enough space | 2, front | Reserve the declared capacity. Patch the length, directory body and zero padding in place. |

A zero length in the front reservation means the file is unfinished.
If the directory cannot fit, finalization fails. You cannot append a tail
directory to a file that declares a front directory.
