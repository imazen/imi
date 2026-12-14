//! Companion CLI for IMI Tabular Profile v1 (`.imitab`):
//! `imitab inspect|head|convert|export`
#![forbid(unsafe_code)]

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use imij_table::{
    ColumnBatch, ColumnData, ColumnType, ColumnView, Field, TableCompression, TableLimits,
    TableReader, TableSchema, TableWriter, TableWriterConfig, Unstoppable,
};

fn usage() {
    eprintln!(
        "imitab — IMI Tabular Profile v1 (.imitab) CLI\n\
         \n\
         USAGE:\n\
           imitab inspect <file.imitab>\n\
           imitab head <file.imitab> [-n ROWS] [--cols c1,c2,...]\n\
           imitab convert <input.csv|tsv> <output.imitab> [--tier instant|fast|balanced|compact] [--rg-rows N]\n\
           imitab export <input.imitab> <output.csv|jsonl> [--cols c1,c2,...]"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let res = match args[0].as_str() {
        "inspect" => cmd_inspect(&args[1..]),
        "head" => cmd_head(&args[1..]),
        "convert" => cmd_convert(&args[1..]),
        "export" => cmd_export(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand {other:?}");
            usage();
            return ExitCode::FAILURE;
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or_else(|| "inspect requires <file.imitab>".to_owned())?;
    let file_len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    let reader = TableReader::open_path(path, TableLimits::default()).map_err(|e| e.to_string())?;
    let m = reader.manifest();
    println!("File:       {path} ({file_len} bytes)");
    println!("Format:     imi.tabular.v{}", m.version());
    println!("Rows:       {}", m.total_rows());
    println!("RowGroups:  {}", m.row_groups().len());
    println!("Columns:    {}", m.schema().len());
    let mut total_cb = 0u64;
    let mut total_rb = 0u64;
    for rg in m.row_groups() {
        for c in rg.cols() {
            total_cb += c.compressed_bytes();
            total_rb += c.raw_bytes();
        }
    }
    let ratio = if total_cb > 0 {
        total_rb as f64 / total_cb as f64
    } else {
        0.0
    };
    println!("DataBytes:  {total_cb} compressed / {total_rb} raw ({ratio:.2}x)");
    println!();
    println!(
        "{:<4} {:<24} {:<14} {:<8} {:<16}",
        "ID", "NAME", "TYPE", "NULL", "POLICY"
    );
    for f in m.schema().fields() {
        println!(
            "{:<4} {:<24} {:<14} {:<8} {:?}",
            f.id(),
            f.name(),
            f.col_type().tag(),
            f.is_nullable(),
            f.null_policy()
        );
    }
    Ok(())
}

fn format_cell(view: &ColumnView<'_>, row: usize) -> String {
    match view {
        ColumnView::U8(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::U16(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::U32(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::U64(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::I8(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::I16(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::I32(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::I64(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::F16(s) => s
            .get(row)
            .map_or_else(|| "NULL".into(), |b| format!("0x{b:04x}")),
        ColumnView::F32(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::F64(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::Bool(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::Utf8(s) => s.get(row).map_or_else(|| "NULL".into(), ToOwned::to_owned),
        ColumnView::Binary(s) => s
            .get(row)
            .map_or_else(|| "NULL".into(), |b| format!("<{} bytes>", b.len())),
        ColumnView::Decimal128(s) => s.get(row).map_or_else(|| "NULL".into(), |v| v.to_string()),
        ColumnView::FixedList(s) => s
            .row_bytes(row)
            .map_or_else(|| "NULL".into(), |_| format!("[{} items]", s.list_len())),
        _ => "?".into(),
    }
}

fn cmd_head(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or_else(|| "head requires <file.imitab>".to_owned())?;
    let mut limit = 10usize;
    let mut cols: Option<Vec<String>> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-n" if i + 1 < args.len() => {
                limit = args[i + 1].parse().map_err(|_| "invalid -n value")?;
                i += 2;
            }
            "--cols" if i + 1 < args.len() => {
                cols = Some(args[i + 1].split(',').map(ToOwned::to_owned).collect());
                i += 2;
            }
            other => return Err(format!("unknown option {other:?}")),
        }
    }
    let reader = TableReader::open_path(path, TableLimits::default()).map_err(|e| e.to_string())?;
    let mut query = reader.query();
    if let Some(ref c) = cols {
        let refs: Vec<&str> = c.iter().map(String::as_str).collect();
        query = query.project(&refs).map_err(|e| e.to_string())?;
    }
    let mut printed_header = false;
    let mut shown = 0usize;
    for batch_res in query.batches() {
        let batch = batch_res.map_err(|e| e.to_string())?;
        let names: Vec<&str> = batch.schema().fields().iter().map(Field::name).collect();
        if !printed_header {
            println!("{}", names.join("\t"));
            printed_header = true;
        }
        let views: Vec<ColumnView<'_>> = names
            .iter()
            .map(|n| batch.column(n).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        for r in 0..batch.num_rows() {
            if shown >= limit {
                return Ok(());
            }
            let line: Vec<String> = views.iter().map(|v| format_cell(v, r)).collect();
            println!("{}", line.join("\t"));
            shown += 1;
        }
    }
    Ok(())
}

fn parse_csv_line(line: &str, delim: char) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.is_empty() {
            in_quotes = true;
        } else if c == delim {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    fields.push(cur);
    fields
}

fn cmd_convert(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("convert requires <input.csv|tsv> <output.imitab>".into());
    }
    let input = &args[0];
    let output = &args[1];
    let mut tier = TableCompression::Balanced;
    let mut rg_rows = 65_536usize;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--tier" if i + 1 < args.len() => {
                tier = match args[i + 1].as_str() {
                    "instant" => TableCompression::Instant,
                    "fast" => TableCompression::Fast,
                    "balanced" => TableCompression::Balanced,
                    "compact" => TableCompression::Compact,
                    other => return Err(format!("unknown tier {other:?}")),
                };
                i += 2;
            }
            "--rg-rows" if i + 1 < args.len() => {
                rg_rows = args[i + 1].parse().map_err(|_| "invalid --rg-rows")?;
                i += 2;
            }
            other => return Err(format!("unknown option {other:?}")),
        }
    }
    let delim = if Path::new(input)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("tsv"))
    {
        '\t'
    } else {
        ','
    };

    let file = File::open(input).map_err(|e| e.to_string())?;
    let mut lines = BufReader::new(file).lines();
    let header_line = lines
        .next()
        .ok_or_else(|| "empty input file".to_owned())?
        .map_err(|e| e.to_string())?;
    let col_names = parse_csv_line(&header_line, delim);
    if col_names.is_empty() {
        return Err("no columns found in header".into());
    }

    let mut rows: Vec<Vec<String>> = Vec::new();
    for line_res in lines {
        let line = line_res.map_err(|e| e.to_string())?;
        if line.is_empty() {
            continue;
        }
        let mut vals = parse_csv_line(&line, delim);
        vals.resize(col_names.len(), String::new());
        rows.push(vals);
    }

    // Simple type inference: i64 -> f64 -> bool -> utf8.
    let mut schema_b = TableSchema::builder();
    let mut col_types = Vec::with_capacity(col_names.len());
    for (ci, name) in col_names.iter().enumerate() {
        let mut all_i64 = !rows.is_empty();
        let mut all_f64 = !rows.is_empty();
        let mut all_bool = !rows.is_empty();
        let mut has_empty = false;
        for r in &rows {
            let v = r[ci].trim();
            if v.is_empty() {
                has_empty = true;
                continue;
            }
            if v.parse::<i64>().is_err() {
                all_i64 = false;
            }
            if v.parse::<f64>().is_err() {
                all_f64 = false;
            }
            if !matches!(v, "true" | "false" | "TRUE" | "FALSE") {
                all_bool = false;
            }
        }
        let ct = if all_i64 {
            ColumnType::I64
        } else if all_f64 {
            ColumnType::F64
        } else if all_bool {
            ColumnType::Bool
        } else {
            ColumnType::Utf8
        };
        let mut f = Field::new(name.trim(), ct.clone());
        if has_empty {
            f = f.nullable();
        }
        schema_b.push(f);
        col_types.push((ct, has_empty));
    }
    let schema = schema_b.build().map_err(|e| e.to_string())?;
    let schema_arc = Arc::new(schema.clone());

    let mut cols = Vec::with_capacity(col_names.len());
    for (ci, (ct, nullable)) in col_types.iter().enumerate() {
        let data = match ct {
            ColumnType::I64 => {
                let mut vals = Vec::with_capacity(rows.len());
                let mut valid = Vec::with_capacity(rows.len());
                for r in &rows {
                    let s = r[ci].trim();
                    if s.is_empty() {
                        vals.push(0);
                        valid.push(0);
                    } else {
                        vals.push(s.parse::<i64>().unwrap_or(0));
                        valid.push(1);
                    }
                }
                ColumnData::I64 {
                    values: vals,
                    valid: nullable.then_some(valid),
                }
            }
            ColumnType::F64 => {
                let mut vals = Vec::with_capacity(rows.len());
                let mut valid = Vec::with_capacity(rows.len());
                for r in &rows {
                    let s = r[ci].trim();
                    if s.is_empty() {
                        vals.push(0.0);
                        valid.push(0);
                    } else {
                        vals.push(s.parse::<f64>().unwrap_or(0.0));
                        valid.push(1);
                    }
                }
                ColumnData::F64 {
                    values: vals,
                    valid: nullable.then_some(valid),
                }
            }
            ColumnType::Bool => {
                let mut vals = Vec::with_capacity(rows.len());
                let mut valid = Vec::with_capacity(rows.len());
                for r in &rows {
                    let s = r[ci].trim();
                    if s.is_empty() {
                        vals.push(0);
                        valid.push(0);
                    } else {
                        vals.push(u8::from(matches!(s, "true" | "TRUE")));
                        valid.push(1);
                    }
                }
                ColumnData::Bool {
                    values: vals,
                    valid: nullable.then_some(valid),
                }
            }
            _ => {
                if *nullable {
                    ColumnData::from_nullable_utf8(rows.iter().map(|r| {
                        let s = r[ci].as_str();
                        if s.is_empty() { None } else { Some(s) }
                    }))
                } else {
                    ColumnData::from_utf8(rows.iter().map(|r| r[ci].as_str()))
                }
            }
        };
        cols.push(data);
    }

    let cfg = TableWriterConfig::new()
        .with_compression(tier)
        .with_row_group_rows(rg_rows);
    let mut writer = TableWriter::create_path(output, schema, cfg).map_err(|e| e.to_string())?;
    if !rows.is_empty() {
        let batch = ColumnBatch::new(schema_arc, cols).map_err(|e| e.to_string())?;
        writer
            .write_batch(&batch, &Unstoppable)
            .map_err(|e| e.to_string())?;
    }
    let manifest = writer.finish(&Unstoppable).map_err(|e| e.to_string())?;
    println!(
        "Wrote {output}: {} rows, {} row groups",
        manifest.total_rows(),
        manifest.row_groups().len()
    );
    Ok(())
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

fn cmd_export(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("export requires <input.imitab> <output.csv|jsonl>".into());
    }
    let input = &args[0];
    let output = &args[1];
    let mut cols: Option<Vec<String>> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--cols" if i + 1 < args.len() => {
                cols = Some(args[i + 1].split(',').map(ToOwned::to_owned).collect());
                i += 2;
            }
            other => return Err(format!("unknown option {other:?}")),
        }
    }
    let jsonl = Path::new(output)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
    let reader =
        TableReader::open_path(input, TableLimits::default()).map_err(|e| e.to_string())?;
    let mut query = reader.query();
    if let Some(ref c) = cols {
        let refs: Vec<&str> = c.iter().map(String::as_str).collect();
        query = query.project(&refs).map_err(|e| e.to_string())?;
    }
    let out_file = File::create(output).map_err(|e| e.to_string())?;
    let mut out = BufWriter::new(out_file);
    let mut wrote_header = false;
    for batch_res in query.batches() {
        let batch = batch_res.map_err(|e| e.to_string())?;
        let names: Vec<&str> = batch.schema().fields().iter().map(Field::name).collect();
        if !jsonl && !wrote_header {
            writeln!(out, "{}", names.join(",")).map_err(|e| e.to_string())?;
            wrote_header = true;
        }
        let views: Vec<ColumnView<'_>> = names
            .iter()
            .map(|n| batch.column(n).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        for r in 0..batch.num_rows() {
            if jsonl {
                write!(out, "{{").map_err(|e| e.to_string())?;
                for (ci, (name, view)) in names.iter().zip(&views).enumerate() {
                    if ci > 0 {
                        write!(out, ",").map_err(|e| e.to_string())?;
                    }
                    let cell = format_cell(view, r);
                    if cell == "NULL" {
                        write!(out, "\"{name}\":null").map_err(|e| e.to_string())?;
                    } else if matches!(
                        view,
                        ColumnView::Utf8(_) | ColumnView::Binary(_) | ColumnView::F16(_)
                    ) {
                        let esc = cell.replace('\\', "\\\\").replace('"', "\\\"");
                        write!(out, "\"{name}\":\"{esc}\"").map_err(|e| e.to_string())?;
                    } else {
                        write!(out, "\"{name}\":{cell}").map_err(|e| e.to_string())?;
                    }
                }
                writeln!(out, "}}").map_err(|e| e.to_string())?;
            } else {
                let row: Vec<String> = views
                    .iter()
                    .map(|v| {
                        let s = format_cell(v, r);
                        if s == "NULL" {
                            String::new()
                        } else {
                            csv_escape(&s)
                        }
                    })
                    .collect();
                writeln!(out, "{}", row.join(",")).map_err(|e| e.to_string())?;
            }
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}
