from pathlib import Path
import pandas as pd

input_csv = Path("results_gnbg/summary_table.csv")
output_md = Path("results_gnbg/summary_table.md")

df = pd.read_csv(input_csv)

df_md = df.copy()
for col in df_md.select_dtypes(include="object").columns:
    df_md[col] = (
        df_md[col]
        .astype(str)
        .str.replace("|", "\\|", regex=False)
        .str.replace("\r\n", " ", regex=False)
        .str.replace("\n", " ", regex=False)
    )

md_table = df_md.to_markdown(index=False)

output_md.parent.mkdir(parents=True, exist_ok=True)
output_md.write_text(md_table + "\n", encoding="utf-8")

print(f"Saved to: {output_md}\n")
print(md_table)