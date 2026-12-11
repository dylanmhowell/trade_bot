from pydantic_settings import BaseSettings, SettingsConfigDict

from instruments import champion_params


_champ = champion_params("mnq")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # TopstepX / ProjectX Gateway API
    # Auth: POST /api/Auth/loginKey with { userName, apiKey }
    topstep_username: str = ""
    topstep_api_key: str = ""
    topstep_base_url: str = "https://api.topstepx.com"
    topstep_account_id: int | None = None

    # Market data / contract selection
    # Practice/sim accounts usually need live=false on Contract/search
    topstep_contract_id: str = ""
    topstep_symbol_search: str = "MNQ"
    topstep_contract_live: bool = False
    topstep_rtc_url: str = "https://rtc.topstepx.com/hubs/market"

    # When true, live-mode strategy actions place real broker orders
    # (still only against whatever account Topstep returns — often simulated)
    topstep_enable_orders: bool = True

    # Always collect live trade ticks whenever main.py is running and CME
    # futures are open, even when the trading strategy is stopped/paused.
    enable_bg_tick_collector: bool = True

    # Instrument: mnq | mes (loads dollar-matched champion geometry)
    instrument: str = "mnq"

    # Strategy parameters (defaults = MNQ champion; overridden by instrument)
    stop_ticks: int = _champ["stop_ticks"]
    lots: int = 2
    tp1_ticks: int = _champ["tp1_ticks"]
    move_be: bool = True
    opp_pull_ticks: int = _champ["opp_pull_ticks"]
    no_friday: bool = True
    atr_mult: float = 0.75
    atr_lookback_days: int = 5
    tp1_min_ticks: int = _champ["tp1_min_ticks"]
    tp1_max_ticks: int = _champ["tp1_max_ticks"]
    tick_cents: int = _champ["tick_cents"]


settings = Settings()
