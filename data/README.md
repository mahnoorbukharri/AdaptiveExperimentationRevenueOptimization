# Dataset Documentation

## Data Source

Kevin Hillstrom, [MineThatData E-Mail Analytics and Data Mining Challenge (2008)](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html).

The dataset comprises 64,000 customers randomly assigned to one of three experimental conditions: Men's Email, Women's Email, or No Email. Customer visits, conversions, and spending were recorded over a two-week period following campaign allocation.

The original dataset contains 64,000 observations and 12 variables. The CSV was obtained through a [public mirror](https://raw.githubusercontent.com/AdityaDabrase/ab-testing-email-marketing/main/data/raw/hillstrom.csv) and verified against the documented SHA-256 checksum.

## Data Acquisition

The original CSV is excluded from the repository to avoid redistributing third-party data. To obtain and verify the dataset, run the following command from the project root:

```bash
python scripts/download_data.py
```

The dataset is saved locally as `data/hillstrom.csv`.

## Data Dictionary

| Variable | Description |
| --- | --- |
| `recency` | Months since the last purchase |
| `history_segment` | Spending category over the previous year |
| `history` | Total spending over the previous year ($) |
| `mens` | Indicator of previous purchases of men's merchandise |
| `womens` | Indicator of previous purchases of women's merchandise |
| `zip_code` | Residential category: urban, suburban, or rural |
| `newbie` | First-time customer within the previous year |
| `channel` | Historical purchasing channel |
| `segment` | Randomized email campaign assignment |
| `visit` | Website visit following campaign allocation |
| `conversion` | Purchase following campaign allocation |
| `spend` | Total spending during the two-week observation period ($) |

## Methodological Considerations

- Customer identifiers are unavailable, so duplicate-looking observations are retained.
- Post-treatment variables (`visit`, `conversion`, and `spend`) are excluded from pre-treatment predictive features.
- Customer spending represents gross revenue rather than profit, as campaign delivery costs are unavailable.
- The dataset reflects consumer behavior in 2008, limiting its generalizability to current retail populations.
- Simulated allocation outcomes are distinguished from observed experimental results.
