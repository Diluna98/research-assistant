
import requests
import logging
from research_assistant.core.config import load_config
import json

logger = logging.getLogger("research_assistant.ollama")



def post_chat(payload):
    config = load_config()

    url = config["ollama_url"].rstrip("/") + "/api/chat"

    response = requests.post(
        url,
        json=payload,
        timeout=config["timeout"]
    )

    response.raise_for_status()

    return response.json()




def chat_or_error(payload):
    try:
        for attempt in range(2):
            try:
                return post_chat(payload)


            except requests.ConnectTimeout:
                if attempt == 0:
                    logger.warning(
                        "Retrying Ollama connection",
                        extra={
                            "event": "ollama_retry",
                            "attempt": attempt + 1,
                            "model": payload.get("model"),
                            "reason": "connection_timeout"
                        }
                    )
                else:
                    raise



    except requests.HTTPError as error:
        print("Ollama request failed.")

        if error.response is not None:
            print("HTTP status:", error.response.status_code)
            print("Server message:", error.response.text)
        else:
            print("Error:", error)


    except requests.ConnectionError as error:
        print("Could not connect to Ollama.")
        print("Details:", error)


    except requests.Timeout as error:
        print("Ollama request timed out.")
        print("Details:", error)


        return None


def stream_chat(payload):
    config = load_config()

    url = config["ollama_url"].rstrip("/") + "/api/chat"

    streaming_payload = {
        **payload,
        "stream": True,
    }

    with requests.post(
        url,
        json=streaming_payload,
        stream=True,
        timeout=config["timeout"],
    ) as response:

        response.raise_for_status()

        completed = False

        for line in response.iter_lines():
            if not line:
                continue

            data = json.loads(line)

            if "error" in data:
                raise RuntimeError(data["error"])

            content = data.get("message", {}).get("content", "")

            if content:
                yield content

            if data.get("done"):
                completed = True
                break

        if not completed:
            raise RuntimeError(
                "Ollama response stream ended unexpectedly"
            )