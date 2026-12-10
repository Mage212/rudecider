"""Тесты эндпоинта пакетного инференса /v1/batch для RuDecider."""

import os
import sys
import unittest
from unittest.mock import MagicMock
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import rudecider.serve.app as serve_app
from rudecider.serve.app import app, BatchSystemOneRequest, SystemOneRequest, QuestionSpec


class TestBatchEndpoint(unittest.TestCase):
    def setUp(self):
        self.orig_model = serve_app.model
        self.orig_encoder = serve_app.encoder
        self.orig_ready = getattr(serve_app, "runtime_ready", False)
        self.client = TestClient(app)

        # Мокируем модель и энкодер
        self.mock_model = MagicMock()
        self.mock_encoder = MagicMock()

        # Мокируем методы энкодера
        self.mock_encoder.encode_state.return_value = [10, 20]
        self.mock_encoder.encode_sample.return_value = MagicMock()
        self.mock_encoder.collate_batch.return_value = {
            "input_ids": torch.zeros((4, 64), dtype=torch.long),
        }

        # Мокируем ответ модели
        def mock_forward(**kwargs):
            B = kwargs["input_ids"].shape[0] if "input_ids" in kwargs else 2
            return {
                "logits": torch.tensor([[2.0, 1.0, 0.0], [0.5, 2.5, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                "probabilities": torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.9, 0.1, 0.0], [0.2, 0.8, 0.0]]),
                "noul_p_yes": torch.tensor([0.85, 0.15, 0.90, 0.05]),
                "expected_score": torch.tensor([1.8, 0.2, 1.5, 0.9]),
            }

        self.mock_model.side_effect = mock_forward
        serve_app.model = self.mock_model
        serve_app.encoder = self.mock_encoder
        serve_app.runtime_ready = True

    def tearDown(self):
        serve_app.model = self.orig_model
        serve_app.encoder = self.orig_encoder
        serve_app.runtime_ready = self.orig_ready

    def test_root_has_batch_endpoint(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("/v1/batch", data["endpoints"])

    def test_batch_inference_success(self):
        payload = {
            "requests": [
                {
                    "state": "Контекст 1: договор поставки оборудования.",
                    "questions": {
                        "doc_class": {
                            "type": "choice",
                            "instructions": "Класс",
                            "options": ["Договор", "Счет", "Акт"],
                        },
                        "is_urgent": {
                            "type": "noul",
                            "instructions": "Срочно?",
                        },
                    },
                },
                {
                    "state": "Контекст 2: претензия по качеству услуг.",
                    "questions": {
                        "severity": {
                            "type": "score",
                            "instructions": "Критичность",
                            "options": ["Низкая", "Средняя", "Высокая"],
                        }
                    },
                },
            ],
            "max_branches_per_batch": 96,
        }

        resp = self.client.post("/v1/batch", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["total_requests"], 2)
        self.assertEqual(len(data["results"]), 2)

        # Проверяем ответы для первого запроса
        res_0 = data["results"][0]
        self.assertEqual(res_0["request_index"], 0)
        self.assertIn("doc_class", res_0["answers"])
        self.assertEqual(res_0["answers"]["doc_class"]["type"], "choice")
        self.assertIn("is_urgent", res_0["answers"])
        self.assertEqual(res_0["answers"]["is_urgent"]["type"], "noul")

        # Проверяем ответы для второго запроса
        res_1 = data["results"][1]
        self.assertEqual(res_1["request_index"], 1)
        self.assertIn("severity", res_1["answers"])
        self.assertEqual(res_1["answers"]["severity"]["type"], "score")

    def test_batch_empty_questions(self):
        payload = {
            "requests": [
                {"state": "Пустой запрос 1", "questions": {}},
                {"state": "Пустой запрос 2", "questions": {}},
            ]
        }
        resp = self.client.post("/v1/batch", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["results"]), 2)
        self.assertEqual(data["results"][0]["answers"], {})
        self.assertEqual(data["results"][1]["answers"], {})

    def test_batch_invalid_question_type_rejected(self):
        payload = {
            "requests": [
                {
                    "state": "Контекст",
                    "questions": {
                        "bad_q": {"type": "unknown_type", "options": ["А", "Б"]}
                    },
                }
            ]
        }
        resp = self.client.post("/v1/batch", json=payload)
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
