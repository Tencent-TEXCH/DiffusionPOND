"""Pure configuration contracts, independent of models and asset preparation."""


class ConfigError(ValueError):
    """An invalid experiment or asset specification."""
