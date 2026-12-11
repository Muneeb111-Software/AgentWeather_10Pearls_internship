import requests

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_historical_weather() -> dict:
    """Fetch initial historical hourly weather data for Abbottabad."""
    hourly_variables = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "rain",
        "pressure_msl",
        "cloud_cover",
        "wind_speed_10m",
        "wind_direction_10m",
        "wind_gusts_10m",
    ]

    params = {
        "latitude": 34.1688,
        "longitude": 73.2215,
        "start_date": "2025-01-01",
        "end_date": "2025-01-07",
        "hourly": ",".join(hourly_variables),
        "timezone": "Asia/Karachi",
    }

    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()
