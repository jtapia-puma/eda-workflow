import logging
import os
from typing import Optional, TypedDict

import pandas as pd
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

logger = logging.getLogger(__name__)
WORKFLOW_NAME = "eda_workflow"
LOG_PATH = os.path.join(os.getcwd(), "logs/")
PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def load_prompt(filename: str) -> str:
    """Load a prompt template from the prompts directory."""
    prompt_path = os.path.join(PROMPTS_DIR, filename)
    with open(prompt_path, "r") as f:
        return f.read()


class EDAWorkflow:
    """
    Exploratory Data Analysis workflow that performs consistent, first-pass analysis of datasets.
    
    Uses a fixed set of predefined analysis tools to produce structured, tabular outputs.
    Operates sequentially and deterministically through baseline EDA steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Attributes
    ----------
    response : dict or None
        Stores the full response after invoke_workflow() is called.
    """
    
    def __init__(
        self,
        model=None,
        log=False,
        log_path=None,
        checkpointer: Optional[object] = None
    ):
        self.model = model
        self.log = log
        self.log_path = log_path
        self.checkpointer = checkpointer
        self.response = None
        self._compiled_graph = make_eda_baseline_workflow(
            model=model,
            log=log,
            log_path=log_path,
            checkpointer=checkpointer
        )
    
    def invoke_workflow(self, filepath: str, **kwargs):
        """
        Run EDA analysis on the provided dataset.
        
        Parameters
        ----------
        filepath : str
            Path to the dataset file.
        **kwargs
            Additional arguments passed to the underlying graph invoke method.
        
        Returns
        -------
        None
            Results are stored in self.response and accessed via getter methods.
        """
        df = pd.read_csv(filepath)
        
        response = self._compiled_graph.invoke({
            "dataframe": df.to_dict(),
            "results": {},
            "observations": {},
            "current_step": "",
            "summary": "",
            "recommendations": [],
        }, **kwargs)
        
        self.response = response
        return None
    
    def get_summary(self):
        """Retrieves the analysis summary."""
        if self.response:
            return self.response.get("summary")
    
    def get_recommendations(self):
        """Retrieves the recommendations."""
        if self.response:
            return self.response.get("recommendations")
    
    def get_results(self):
        """Retrieves the full analysis results."""
        if self.response:
            return self.response.get("results")
    
    def get_observations(self):
        """Retrieves all observations from analysis steps."""
        if self.response:
            return self.response.get("observations")


def make_eda_baseline_workflow(
    model=None,
    log=False,
    log_path=None,
    checkpointer: Optional[object] = None
):
    """
    Factory function that creates a compiled LangGraph workflow for baseline EDA.
    
    Performs automated first-pass analysis with fixed analysis steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Returns
    -------
    CompiledStateGraph
        Compiled LangGraph workflow ready to process EDA requests.
    """
    if log:
        if log_path is None:
            log_path = LOG_PATH
        if not os.path.exists(log_path):
            os.makedirs(log_path)
    
    class EDAState(TypedDict):
        dataframe: dict
        results: dict
        observations: dict[str, list[str]]
        current_step: str
        summary: str
        recommendations: list[str]
    
    def profile_dataset_node(state: EDAState):
        """Generate dataset profile with basic statistics."""
        logger.info("Profiling dataset")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        
        profile = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "numeric_summary": (
                df[numeric_cols].describe().to_dict() if numeric_cols else {}
            ),
            "categorical_summary": {
                col: df[col].value_counts().head(10).to_dict()
                for col in categorical_cols
            },
        }
        
        results["profile_dataset"] = profile
        
        return {
            "current_step": "profile_dataset",
            "results": results,
        }
    
    def analyze_missingness_node(state: EDAState):
        """Analyze missing values in the dataset."""
        logger.info("Analyzing missingness")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        missing_count = df.isnull().sum().to_dict()
        missing_pct = (
            (df.isnull().sum() / len(df) * 100).round(2).to_dict()
        )
        
        high_missing = {col: pct for col, pct in missing_pct.items() if pct > 20}
        
        missingness = {
            "total_rows": len(df),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "high_missing_columns": high_missing,
            "complete_rows": int(df.dropna().shape[0]),
            "complete_rows_pct": (
                round(df.dropna().shape[0] / len(df) * 100, 2)
                if len(df) > 0 else 0
            ),
        }
        
        results["analyze_missingness"] = missingness
        
        return {
            "current_step": "analyze_missingness",
            "results": results,
        }
    
    def compute_aggregates_node(state: EDAState):
        """Compute group-by aggregates on key columns."""
        logger.info("Computing aggregates")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        # Prefer low-cardinality categoricals for grouping (skip IDs / high-card columns)
        group_cols = [
            col for col in categorical_cols
            if 1 < df[col].nunique(dropna=True) <= 50
        ]

        group_summaries = {}
        for group_col in group_cols:
            if not numeric_cols:
                group_summaries[group_col] = (
                    df.groupby(group_col, dropna=False)
                    .size()
                    .sort_values(ascending=False)
                    .head(20)
                    .to_dict()
                )
            else:
                grouped = (
                    df.groupby(group_col, dropna=False)[numeric_cols]
                    .agg(["count", "mean", "sum", "min", "max"])
                )
                # Flatten MultiIndex columns for JSON-friendly output
                grouped.columns = [
                    f"{metric}_{stat}" for metric, stat in grouped.columns
                ]
                group_summaries[group_col] = (
                    grouped.sort_values(by=grouped.columns[0], ascending=False)
                    .head(20)
                    .round(2)
                    .to_dict(orient="index")
                )

        aggregates = {
            "group_columns": group_cols,
            "numeric_columns": numeric_cols,
            "group_summaries": group_summaries,
            "overall_totals": (
                df[numeric_cols].sum().round(2).to_dict() if numeric_cols else {}
            ),
        }

        results["compute_aggregates"] = aggregates

        return {
            "current_step": "compute_aggregates",
            "results": results,
        }
    
    def analyze_relationships_node(state: EDAState):
        """Analyze relationships between variables."""
        logger.info("Analyzing relationships")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        correlation_matrix = {}
        strong_correlations = []
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr(method="pearson").round(3)
            correlation_matrix = corr.to_dict()

            # Pairwise strong |r| >= 0.5 (exclude self-pairs)
            for i, col_a in enumerate(numeric_cols):
                for col_b in numeric_cols[i + 1:]:
                    r = corr.loc[col_a, col_b]
                    if pd.notna(r) and abs(r) >= 0.5:
                        strong_correlations.append({
                            "column_a": col_a,
                            "column_b": col_b,
                            "correlation": float(r),
                        })

        # Numeric means by low-cardinality categorical (simple association signal)
        categorical_numeric_means = {}
        for cat_col in categorical_cols:
            if df[cat_col].nunique(dropna=True) > 20 or not numeric_cols:
                continue
            means = (
                df.groupby(cat_col, dropna=False)[numeric_cols]
                .mean()
                .round(2)
            )
            categorical_numeric_means[cat_col] = means.to_dict(orient="index")

        relationships = {
            "numeric_columns": numeric_cols,
            "correlation_matrix": correlation_matrix,
            "strong_correlations": strong_correlations,
            "categorical_numeric_means": categorical_numeric_means,
        }

        results["analyze_relationships"] = relationships

        return {
            "current_step": "analyze_relationships",
            "results": results,
        }
    
    def check_duplicates_node(state: EDAState):
        """Check duplicate rows and ID-column uniqueness."""
        logger.info("Checking duplicates and ID integrity")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        duplicate_row_count = int(df.duplicated().sum())
        duplicate_row_pct = (
            round(duplicate_row_count / len(df) * 100, 2) if len(df) > 0 else 0
        )

        # Columns that look like IDs: high uniqueness relative to row count
        id_column_checks = {}
        for col in df.columns:
            nunique = int(df[col].nunique(dropna=True))
            uniqueness_pct = (
                round(nunique / len(df) * 100, 2) if len(df) > 0 else 0
            )
            looks_like_id = uniqueness_pct >= 95 or "id" in str(col).lower()
            if not looks_like_id:
                continue

            dup_count = int(df[col].duplicated().sum())
            id_column_checks[col] = {
                "nunique": nunique,
                "uniqueness_pct": uniqueness_pct,
                "duplicate_value_count": dup_count,
                "is_unique": dup_count == 0,
            }

        duplicates = {
            "total_rows": len(df),
            "duplicate_row_count": duplicate_row_count,
            "duplicate_row_pct": duplicate_row_pct,
            "id_column_checks": id_column_checks,
        }

        results["check_duplicates"] = duplicates

        return {
            "current_step": "check_duplicates",
            "results": results,
        }   

    def check_consistency_node(state: EDAState):
        """Check row-level business-rule consistency (qty * price ≈ total)."""
        logger.info("Checking consistency rules")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        # Resolve expected cafe-sales columns if present
        col_map = {c.lower().strip(): c for c in df.columns}
        qty_col = col_map.get("quantity")
        price_col = col_map.get("price per unit")
        total_col = col_map.get("total spent")

        rule_checks = {}
        if qty_col and price_col and total_col:
            expected = df[qty_col] * df[price_col]
            actual = df[total_col]
            # Allow small float tolerance
            mismatch_mask = (
                expected.notna()
                & actual.notna()
                & ((expected - actual).abs() > 0.01)
            )
            mismatch_count = int(mismatch_mask.sum())
            comparable_count = int((expected.notna() & actual.notna()).sum())

            sample = df.loc[
                mismatch_mask,
                [qty_col, price_col, total_col],
            ].head(5).copy()
            sample["expected_total"] = expected.loc[mismatch_mask].head(5)

            rule_checks["quantity_times_price_equals_total"] = {
                "quantity_column": qty_col,
                "price_column": price_col,
                "total_column": total_col,
                "comparable_rows": comparable_count,
                "mismatch_count": mismatch_count,
                "mismatch_pct": (
                    round(mismatch_count / comparable_count * 100, 2)
                    if comparable_count > 0 else 0
                ),
                "mismatch_sample": sample.round(2).to_dict(orient="records"),
            }
        else:
            rule_checks["quantity_times_price_equals_total"] = {
                "status": "skipped",
                "reason": "Required columns not found (Quantity, Price Per Unit, Total Spent)",
                "available_columns": df.columns.tolist(),
            }

        # Basic numeric sanity: negatives / zeros on money-like columns
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        numeric_sanity = {}
        for col in numeric_cols:
            series = df[col]
            numeric_sanity[col] = {
                "negative_count": int((series < 0).sum()),
                "zero_count": int((series == 0).sum()),
                "min": float(series.min()) if series.notna().any() else None,
                "max": float(series.max()) if series.notna().any() else None,
            }

        consistency = {
            "rule_checks": rule_checks,
            "numeric_sanity": numeric_sanity,
        }

        results["check_consistency"] = consistency

        return {
            "current_step": "check_consistency",
            "results": results,
        }

    def detect_outliers_node(state: EDAState):
        """Detect outliers and distribution shape for numeric columns."""
        logger.info("Detecting outliers")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        outlier_summary = {}

        for col in numeric_cols:
            series = df[col].dropna()
            if series.empty:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (df[col] < lower) | (df[col] > upper)
            outlier_count = int(outlier_mask.fillna(False).sum())

            outlier_summary[col] = {
                "count": int(series.count()),
                "mean": round(float(series.mean()), 3),
                "std": round(float(series.std()), 3) if len(series) > 1 else 0,
                "skewness": round(float(series.skew()), 3) if len(series) > 2 else 0,
                "q1": round(float(q1), 3),
                "q3": round(float(q3), 3),
                "iqr": round(float(iqr), 3),
                "lower_bound": round(float(lower), 3),
                "upper_bound": round(float(upper), 3),
                "outlier_count": outlier_count,
                "outlier_pct": (
                    round(outlier_count / len(df) * 100, 2) if len(df) > 0 else 0
                ),
                "outlier_sample_values": (
                    df.loc[outlier_mask, col].dropna().head(5).round(3).tolist()
                ),
            }

        outliers = {
            "method": "IQR (1.5x)",
            "numeric_columns": numeric_cols,
            "columns": outlier_summary,
        }

        results["detect_outliers"] = outliers

        return {
            "current_step": "detect_outliers",
            "results": results,
        }        

    def analyze_time_trends_node(state: EDAState):
        """Analyze date/time trends if a parseable date column exists."""
        logger.info("Analyzing time trends")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        # Prefer an explicit date-like column name; else try object columns
        date_candidates = [
            c for c in df.columns
            if any(k in str(c).lower() for k in ["date", "time", "timestamp", "day"])
        ]
        if not date_candidates:
            date_candidates = df.select_dtypes(include=["object"]).columns.tolist()

        date_col = None
        parsed = None
        for col in date_candidates:
            trial = pd.to_datetime(df[col], errors="coerce")
            valid_pct = trial.notna().mean() * 100
            if valid_pct >= 80:
                date_col = col
                parsed = trial
                break

        if date_col is None:
            results["analyze_time_trends"] = {
                "status": "skipped",
                "reason": "No parseable date/time column found",
                "checked_columns": date_candidates,
            }
            return {
                "current_step": "analyze_time_trends",
                "results": results,
            }

        work = df.copy()
        work["_parsed_date"] = parsed
        work = work.dropna(subset=["_parsed_date"])
        work["_day"] = work["_parsed_date"].dt.date.astype(str)
        work["_week"] = work["_parsed_date"].dt.to_period("W").astype(str)

        numeric_cols = work.select_dtypes(include=["number"]).columns.tolist()
        # Prefer a revenue-like metric if present
        metric_col = None
        for candidate in ["Total Spent", "total spent", "amount", "revenue"]:
            if candidate in work.columns:
                metric_col = candidate
                break
        if metric_col is None and numeric_cols:
            metric_col = numeric_cols[0]

        daily = work.groupby("_day").size().rename("transaction_count")
        weekly = work.groupby("_week").size().rename("transaction_count")

        daily_metric = {}
        weekly_metric = {}
        if metric_col:
            daily_metric = (
                work.groupby("_day")[metric_col].sum().round(2).tail(14).to_dict()
            )
            weekly_metric = (
                work.groupby("_week")[metric_col].sum().round(2).tail(12).to_dict()
            )

        trends = {
            "date_column": date_col,
            "parsed_rows": len(work),
            "parse_success_pct": round(len(work) / len(df) * 100, 2) if len(df) else 0,
            "date_min": str(work["_parsed_date"].min().date()),
            "date_max": str(work["_parsed_date"].max().date()),
            "metric_column": metric_col,
            "daily_transaction_counts_tail": daily.tail(14).to_dict(),
            "weekly_transaction_counts_tail": weekly.tail(12).to_dict(),
            "daily_metric_sum_tail": daily_metric,
            "weekly_metric_sum_tail": weekly_metric,
            "busiest_day": {
                "date": str(daily.idxmax()) if len(daily) else None,
                "transaction_count": int(daily.max()) if len(daily) else 0,
            },
            "quietest_day": {
                "date": str(daily.idxmin()) if len(daily) else None,
                "transaction_count": int(daily.min()) if len(daily) else 0,
            },
        }

        results["analyze_time_trends"] = trends

        return {
            "current_step": "analyze_time_trends",
            "results": results,
        }

    def extract_observations_node(state: EDAState):
        """Extract observations from the latest analysis results using LLM."""
        logger.info("Extracting observations")
        
        current_step = state.get("current_step", "")
        results = state.get("results", {})
        observations = state.get("observations", {})
        
        if model is None or not current_step or current_step not in results:
            return {"observations": observations}
        
        step_results = results.get(current_step, {})
        
        class ObservationOutput(BaseModel):
            observations: list[str] = Field(description="1-2 concise, actionable observations")
        
        observation_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("extract_observations_system.txt")),
            ("human", load_prompt("extract_observations_human.txt")),
        ])
        
        chain = observation_prompt | model.with_structured_output(ObservationOutput)
        response = chain.invoke({
            "step_name": current_step.replace("_", " ").title(),
            "results": str(step_results)
        })
        
        observations[current_step] = response.observations
        
        return {
            "observations": observations,
        }
    
    def synthesize_findings_node(state: EDAState):
        """Synthesize accumulated findings into summary and recommendations."""
        logger.info("Synthesizing findings")
        
        observations = state.get("observations", {})
        
        if model is None:
            return {
                "summary": "No LLM provided for synthesis",
                "recommendations": [],
            }
        
        class SynthesisOutput(BaseModel):
            summary: str = Field(description="A concise 2-3 sentence summary of key findings")
            recommendations: list[str] = Field(description="3-5 actionable recommendations")
        
        all_observations = []
        for step_name, step_obs in observations.items():
            all_observations.append(f"\n{step_name.replace('_', ' ').title()}:")
            for obs in step_obs:
                all_observations.append(f"  - {obs}")
        
        observations_text = "\n".join(all_observations)
        
        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("synthesize_findings_system.txt")),
            ("human", load_prompt("synthesize_findings_human.txt")),
        ])
        
        chain = synthesis_prompt | model.with_structured_output(SynthesisOutput)
        response = chain.invoke({"observations": observations_text})
        
        return {
            "summary": response.summary,
            "recommendations": response.recommendations,
        }
    
    workflow = StateGraph(EDAState)

    workflow.add_node("profile_dataset", profile_dataset_node)
    workflow.add_node("extract_observations_1", extract_observations_node)
    workflow.add_node("analyze_missingness", analyze_missingness_node)
    workflow.add_node("extract_observations_2", extract_observations_node)
    workflow.add_node("compute_aggregates", compute_aggregates_node)
    workflow.add_node("extract_observations_3", extract_observations_node)
    workflow.add_node("analyze_relationships", analyze_relationships_node)
    workflow.add_node("extract_observations_4", extract_observations_node)
    workflow.add_node("check_duplicates", check_duplicates_node)
    workflow.add_node("extract_observations_5", extract_observations_node)
    workflow.add_node("check_consistency", check_consistency_node)
    workflow.add_node("extract_observations_6", extract_observations_node)
    workflow.add_node("detect_outliers", detect_outliers_node)
    workflow.add_node("extract_observations_7", extract_observations_node)
    workflow.add_node("analyze_time_trends", analyze_time_trends_node)
    workflow.add_node("extract_observations_8", extract_observations_node)
    workflow.add_node("synthesize_findings", synthesize_findings_node)

    workflow.set_entry_point("profile_dataset")

    workflow.add_edge("profile_dataset", "extract_observations_1")
    workflow.add_edge("extract_observations_1", "analyze_missingness")
    workflow.add_edge("analyze_missingness", "extract_observations_2")
    workflow.add_edge("extract_observations_2", "compute_aggregates")
    workflow.add_edge("compute_aggregates", "extract_observations_3")
    workflow.add_edge("extract_observations_3", "analyze_relationships")
    workflow.add_edge("analyze_relationships", "extract_observations_4")
    workflow.add_edge("extract_observations_4", "check_duplicates")
    workflow.add_edge("check_duplicates", "extract_observations_5")
    workflow.add_edge("extract_observations_5", "check_consistency")
    workflow.add_edge("check_consistency", "extract_observations_6")
    workflow.add_edge("extract_observations_6", "detect_outliers")
    workflow.add_edge("detect_outliers", "extract_observations_7")
    workflow.add_edge("extract_observations_7", "analyze_time_trends")
    workflow.add_edge("analyze_time_trends", "extract_observations_8")
    workflow.add_edge("extract_observations_8", "synthesize_findings")
    workflow.add_edge("synthesize_findings", END)
    
    app = workflow.compile(checkpointer=checkpointer, name=WORKFLOW_NAME)
    
    return app
