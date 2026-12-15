# V4 still-image inventory

Use `imi-inventory` to see which bytes belong to metadata, compressed image
data and framing. It reads one V4 still from a file or stdin and prints a
tab-separated table. Build the tool from the workspace root.

```sh
cargo build --locked -p imij --profile fast-test --features inventory --bin imi-inventory
target/fast-test/imi-inventory inventory --tsv image.imi
target/fast-test/imi-inventory inventory --tsv - < image.imi
```

In Rust, enable the `inventory` feature and call
`imij::validation::inventory::inspect` with an immutable `ReadAt` source.
The CLI is a workspace tool. Its output omits paths and metadata values.
Rows use format-defined tags and labels. Unknown ancillary tags are withheld
and reported as `unknown`. Check for these rows even when the command succeeds.

The V4 positional parser supplies header records, chunks, DATA setup and
object boundaries. Gain maps include separate parameter, alternate CICP,
alternate ICC and embedded image ranges when present. Offsets are absolute, including those
inside previews and gain maps. Children overlap their parents. Sum only
depth-zero rows for file length. The shared
`zencodec::inventory::Inventory::validate` checks all declared container bodies.

This is a structural audit. It does not expand every metadata value or
reconstruct pixels. Use [strict validation](../../docs/VALIDATION.md) to check pixels. Sequences and
plane sets are outside the still-image scope. Files use positional reads.
Both inputs have a 256 MiB limit. Stdin is buffered.
Other limits include 64 KiB headers, 16 MiB of encoded metadata, 4,096 chunks
per image, 65,536 parts, 32 images and four levels of nesting below the root.
Recognizable non-chunk suffixes get a trailing row and a failing exit status.
Read failures, parsing errors and exceeded limits produce a fixed error row
and a failing exit status. Never treat a failed invocation as clean coverage.

## Generated fixtures

```sh
out=$(mktemp -d)
IMI_FIXTURES="$out" cargo test --locked -p imij --features inventory --test inventory
```

The tests write five V4 files to the empty directory, check full validation
and byte coverage, and compare file and stdin output. Without `IMI_FIXTURES`
they run the same checks using temporary files. The separate negative tests
exercise unknown chunks, suffixes, truncation, file size and nesting limits.
