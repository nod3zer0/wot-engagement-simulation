"""Data collection utilities for simulation metrics."""

import mesa
import pandas as pd


class SnapshotDataCollector(mesa.DataCollector):
    """DataCollector that stores snapshots of model state for analysis."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._model_records: list[dict] = []

    def collect(self, model):
        """Collect model metrics at current step."""
        model_data = {name: func(model) for name, func in self.model_reporters.items()}
        self._model_records.append(model_data)

    def get_model_vars_dataframe(self):
        """Get collected data as pandas DataFrame."""
        records = list(self._model_records)
        if not records:
            return pd.DataFrame({name: [] for name in self.model_reporters})
        frame = pd.DataFrame(records)
        return frame.reindex(columns=list(self.model_reporters.keys()))
