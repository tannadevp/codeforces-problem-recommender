"""Bounded, retrying Codeforces API client."""
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class ApiError(Exception):
    pass


def fetch(method, **params):
    retries = Retry(total=2, backoff_factor=1, status_forcelist=(429,500,502,503,504),
                    allowed_methods={"GET"}, retry_after_max=10)
    try:
        with requests.Session() as session:
            session.mount("https://", HTTPAdapter(max_retries=retries))
            response = session.get("https://codeforces.com/api/" + method,
                                   params=params, timeout=(4,15))
            if response.status_code != 400:
                response.raise_for_status()
            body = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise ApiError("Codeforces is unavailable. Please try again later.") from exc
    if not isinstance(body, dict):
        raise ApiError("Unexpected response from Codeforces.")
    if body.get("status") != "OK":
        raise ApiError(body.get("comment") or "Codeforces rejected the request.")
    if "result" not in body:
        raise ApiError("Codeforces returned incomplete data.")
    return body["result"]


def user_data(handle):
    users = fetch("user.info", handles=handle)
    if not users or not isinstance(users,list) or not isinstance(users[0],dict):
        raise ApiError("Handle not found.")
    submissions = fetch("user.status", handle=handle)
    if not isinstance(submissions,list):
        raise ApiError("Invalid submission history.")
    return users[0].get("rating"), submissions

