"""Load test for MYTHOS AI chat API using locust."""
from locust import HttpUser, task, between


class ChatUser(HttpUser):
    wait_time = between(1, 3)

    @task(3)
    def send_message(self):
        self.client.post("/api/chat", json={
            "text": "Tell me about artificial intelligence",
            "session_id": "load-test",
        })

    @task(1)
    def check_status(self):
        self.client.get("/api/status")

    @task(1)
    def list_agents(self):
        self.client.get("/api/agents")
