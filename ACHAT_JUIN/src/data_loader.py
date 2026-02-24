import pandas as pd
import numpy as np
import os
import logging
from src.config import ProjectConfig

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, config: ProjectConfig):
        self.config = config
        self.flat_prime_path = os.path.join(config.paths.data_dir, config.paths.flat_prime_file)
        self.option_path = os.path.join(config.paths.data_dir, config.paths.option_file)

    def load_prices(self) -> pd.DataFrame:
        df = pd.read_csv(self.flat_prime_path)

        # Standardize columns
        col_map = {
            'Date': 'date',
            'CLOSE_CBOT': 'close_cbot',
            'CLOSE_Argentine': 'close_argentine',
            'FUT_BASIS': 'fut_basis'
        }
        df.rename(columns=col_map, inplace=True)

        # Datetime processing
        df['date'] = pd.to_datetime(df['date'])
        df.sort_values('date', inplace=True)
        df.set_index('date', inplace=True)

        # Forward fill missing values
        null_counts = df.isnull().sum()
        if null_counts.sum() > 0:
            logger.info(f"Forward filling missing values:\n{null_counts}")
            df.ffill(inplace=True)

        # Core Calculations
        cf = self.config.business_assumptions.conversion_factor

        df['FLAT'] = df['close_argentine']
        df['BASIS'] = df['fut_basis']
        df['CBOT_conv'] = df['close_cbot'] * cf
        df['PRIME'] = (df['close_cbot'] + df['fut_basis']) * cf

        # Compute daily absolute changes
        df['FLAT_diff'] = df['FLAT'].diff()
        df['PRIME_diff'] = df['PRIME'].diff()
        df['CBOT_conv_diff'] = df['CBOT_conv'].diff()
        df['BASIS_diff'] = df['BASIS'].diff()

        # Compute daily percentage returns
        df['FLAT_ret'] = df['FLAT'].pct_change()
        df['PRIME_ret'] = df['PRIME'].pct_change()
        df['CBOT_ret'] = df['close_cbot'].pct_change()
        
        # For basis, pct_change can be unstable if near zero, diff is often better. We add simple pct for reference.
        # df['BASIS_ret'] = df['fut_basis'].pct_change()  # Can result in inf/nans if crossing zero

        df.dropna(inplace=True)
        return df

    def load_options(self) -> pd.DataFrame:
        df = pd.read_csv(self.option_path)

        # Standardize strikes (divide by 100 based on standard CBOT tick mappings)
        if 'Strike' in df.columns:
            df['Strike_CBOT'] = df['Strike'] / 100.0

        # Create standard columns if some are missing
        if 'Call Premium' not in df.columns:
            # We use 'Call Last' or 'Call Theo Price' as the premium proxy
            if 'Call Last' in df.columns:
                # If Call Last is missing, fallback to Theo Price
                df['Call Premium'] = df['Call Last'].fillna(df['Call Theo Price'])
            else:
                df['Call Premium'] = df['Call Theo Price']
                
        return df

    def generate_data_quality_report(self, prices_df: pd.DataFrame, options_df: pd.DataFrame):
        os.makedirs(self.config.paths.output_dir, exist_ok=True)
        report_path = os.path.join(self.config.paths.output_dir, "data_quality_report.txt")
        with open(report_path, "w") as f:
            f.write("=== DATA QUALITY REPORT ===\n\n")
            f.write("1. HISTORICAL PRICES\n")
            f.write(f"Shape: {prices_df.shape}\n")
            f.write(f"Date Range: {prices_df.index.min().date()} to {prices_df.index.max().date()}\n")
            f.write(f"Number of Missing Values in processed: {prices_df.isnull().sum().sum()}\n")
            f.write("\nSummary Stats:\n")
            f.write(prices_df[['FLAT', 'PRIME', 'CBOT_conv', 'BASIS']].describe().to_string())
            
            f.write("\n\n2. OPTIONS DATA\n")
            f.write(f"Shape: {options_df.shape}\n")
            if 'Strike_CBOT' in options_df.columns:
                f.write(f"Strikes Range: {options_df['Strike_CBOT'].min()} to {options_df['Strike_CBOT'].max()}\n")
            f.write(f"Number of Missing Values: {options_df.isnull().sum().sum()}\n")
            f.write("\nAvailable Columns:\n")
            f.write(", ".join(options_df.columns.tolist()) + "\n")
