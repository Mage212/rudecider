"""Тесты валидации запросов и безопасности логирования API инференса."""

import os
import sys
import unittest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from unittest.mock import MagicMock
import rudecider.serve.app as serve_app
from rudecider.serve.app import app, QuestionSpec, SystemOneRequest


class TestServeContractAndSecurity(unittest.TestCase):
    def setUp(self):
        self.orig_model = serve_app.model
        self.orig_encoder = serve_app.encoder
        self.orig_ready = getattr(serve_app, "runtime_ready", False)
        serve_app.model = MagicMock()
        serve_app.encoder = MagicMock()
        # /v1/systemone требует честный кортеж (токены, исходная длина)
        serve_app.encoder.encode_state_with_meta.return_value = ([10, 20], 2)
        serve_app.runtime_ready = True

    def tearDown(self):
        serve_app.model = self.orig_model
        serve_app.encoder = self.orig_encoder
        serve_app.runtime_ready = self.orig_ready
    def test_request_pydantic_schema(self):
        req = SystemOneRequest(
            state="Уважаемый партнер! Направляем акт.",
            questions={
                "q1": QuestionSpec(
                    type="choice",
                    instructions="Определите тип",
                    options=["Акт", "Счет"],
                )
            },
        )
        self.assertEqual(len(req.questions), 1)
        self.assertEqual(req.questions["q1"].type, "choice")

    def test_empty_questions_fast_path(self):
        # Приложение без загрузки тяжелой модели должно корректно отвечать на пустой список вопросов
        client = TestClient(app)
        resp = client.post("/v1/systemone", json={"state": "Контекст", "questions": {}})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["answers"], {})

    def test_invalid_choice_duplicate_options_rejected(self):
        # API-путь ослаблен (allow_loose_options, спека допускает регистровые
        # дубли GPQA "mW"/"MW"): такие опции ПРИНИМАЮТСЯ; строгий дубль-контракт
        # остаётся в DecisionSample.validate() и покрыт contract-тестами.
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {
                    "doc_type": {
                        "type": "choice",
                        "instructions": "Тип документа",
                        "options": ["Акт", "акт"],
                    }
                },
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(resp.json()["answers"]["doc_type"]["choice"], ("0", "1"))
    def test_empty_instructions_uses_fallback(self):
        import torch
        from rudecider.contract import TASK_PROMPTS, TaskType

        serve_app.encoder.encode_sample.return_value = {"input_ids": [1, 2]}
        serve_app.encoder.collate_batch.return_value = {"input_ids": torch.tensor([[1, 2]])}
        mock_out = {
            "logits": torch.tensor([[1.0, 2.0]]),
            "probabilities": torch.tensor([[0.2, 0.8]]),
            "noul_p_yes": torch.tensor([0.8]),
            "expected_score": torch.tensor([1.5]),
        }
        serve_app.model.return_value = mock_out

        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {
                    "q1": {
                        "type": "choice",
                        "instructions": "",
                        "options": ["А", "Б"],
                    }
                },
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        self.assertEqual(encoded_sample.instructions, TASK_PROMPTS[TaskType.CHOICE])

    def test_dict_criteria_normalization(self):
        import torch
        serve_app.encoder.encode_sample.return_value = {"input_ids": [1, 2]}
        serve_app.encoder.collate_batch.return_value = {"input_ids": torch.tensor([[1, 2]])}
        mock_out = {
            "logits": torch.tensor([[1.0, 2.0]]),
            "probabilities": torch.tensor([[0.2, 0.8]]),
            "noul_p_yes": torch.tensor([0.8]),
            "expected_score": torch.tensor([1.5]),
        }
        serve_app.model.return_value = mock_out

        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {
                    "q1": {
                        "type": "choice",
                        "instructions": "Инструкция",
                        "criteria": {"low": "Низкий", "high": "Высокий"},
                    }
                },
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        # В v3.1: ключи словаря скрыты от языкового энкодера, а варианты канонизированы
        self.assertEqual(encoded_sample.options, ["Высокий", "Низкий"])

    def test_pii_safety_logging(self):
        import logging
        self._mock_runtime_for_inference()
        log_records = []

        class TestLogHandler(logging.Handler):
            def emit(self, record):
                log_records.append(self.format(record))

        handler = TestLogHandler()
        serve_app.logger.addHandler(handler)
        secret_state = "SUPER_SECRET_PASSPORT_998877_TOP_SECRET"
        try:
            client = TestClient(app)
            client.post(
                "/v1/systemone",
                json={"state": secret_state, "questions": {"q1": {"type": "noul"}}},
            )
            self.assertTrue(any("[REQ" in m for m in log_records))
            for log_msg in log_records:
                self.assertNotIn(secret_state, log_msg)
        finally:
            serve_app.logger.removeHandler(handler)

    def test_max_state_length_constraint(self):
        # Лимит проверяется по ОТРЕНДЕРЕННОМУ state в обработчике (422), а не в
        # pydantic: спека System One разрешит и объекты. Пустой questions не
        # обходит проверку состояния.
        client = TestClient(app)
        oversized_state = "A" * (serve_app.MAX_STATE_CHARS + 1)
        for questions in ({"q1": {"type": "noul"}}, {}):
            with self.subTest(questions=questions):
                resp = client.post("/v1/systemone", json={"state": oversized_state, "questions": questions})
                self.assertEqual(resp.status_code, 422)
                self.assertIn("rendered state exceeds", resp.json()["detail"])
        empty = client.post("/v1/systemone", json={"state": "ok", "questions": {}})
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.json()["answers"], {})

    def test_questions_within_spec_suite_sizes(self):
        # Спека System One: >= 64 вопроса на запрос; публичные сьюты шлют 64-65.
        self._mock_runtime_for_inference(n_rows=96)
        client = TestClient(app)
        questions = {f"q{i}": {"type": "noul"} for i in range(65)}
        resp = client.post("/v1/systemone", json={"state": "Контекст", "questions": questions})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.json()["answers"]), 65)

    def test_max_questions_constraint(self):
        client = TestClient(app)
        too_many_questions = {f"q{i}": {"type": "noul"} for i in range(129)}
        resp = client.post("/v1/systemone", json={"state": "Контекст", "questions": too_many_questions})
        self.assertEqual(resp.status_code, 422)

    def test_max_total_options_constraint(self):
        client = TestClient(app)
        # 5 вопросов по 210 опций = 1050 суммарно (> 1024), каждый в пределах 255
        questions = {
            f"q{i}": {
                "type": "choice",
                "instructions": f"Вопрос {i}",
                "options": [f"Вариант {i}-{j}" for j in range(210)],
            }
            for i in range(5)
        }
        resp = client.post("/v1/systemone", json={"state": "Контекст", "questions": questions})
        self.assertEqual(resp.status_code, 422)
        self.assertIn("total options across all questions exceed", resp.json()["detail"])

    def _mock_runtime_for_inference(self, n_rows: int = 8, k: int = 2):
        """Мок энкодера/модели для полного прохода соло-инференса.

        n_rows — запас строк результата (по числу задач в чанке), k — ширина
        logits (по числу опций): _format_prediction срезает [:num_opts].
        """
        import torch

        serve_app.encoder.encode_sample.return_value = {"input_ids": [1, 2]}
        serve_app.encoder.collate_batch.return_value = {"input_ids": torch.tensor([[1, 2]])}
        logits = torch.linspace(0.0, 1.0, k).unsqueeze(0).repeat(n_rows, 1)
        serve_app.model.reset_mock(return_value=True, side_effect=True)
        serve_app.model.return_value = {
            "logits": logits,
            "probabilities": torch.softmax(logits, dim=-1),
            "noul_p_yes": torch.tensor([0.8] * n_rows),
            "expected_score": torch.tensor([1.5] * n_rows),
        }

    def test_instructions_object_rendered_as_canonical_json(self):
        # Спека System One: instructions — строка ИЛИ объект
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {
                    "q1": {
                        "type": "choice",
                        "instructions": {"goal": "Выбрать тип", "rules": ["по каталогу"]},
                        "options": ["А", "Б"],
                    }
                },
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        self.assertEqual(
            encoded_sample.instructions,
            '{"goal": "Выбрать тип", "rules": ["по каталогу"]}',
        )

    def test_instructions_empty_object_uses_fallback(self):
        self._mock_runtime_for_inference()
        from rudecider.contract import TASK_PROMPTS, TaskType

        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"q1": {"type": "choice", "instructions": {}, "options": ["А", "Б"]}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        self.assertEqual(encoded_sample.instructions, TASK_PROMPTS[TaskType.CHOICE])

    def test_state_object_and_empty_state_accepted(self):
        # Спека System One: state — строка (может быть пустой) ИЛИ объект
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": {"doc": "Акт №3", "amount": 100},
                "questions": {"q1": {"type": "noul"}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        rendered = serve_app.encoder.encode_state_with_meta.call_args[0][0]
        self.assertEqual(rendered, '{"amount": 100, "doc": "Акт №3"}')

        resp_empty = client.post(
            "/v1/systemone",
            json={"state": "", "questions": {"q1": {"type": "noul"}}},
        )
        self.assertEqual(resp_empty.status_code, 200)

    def test_options_151_within_spec(self):
        # Публичные сьюты (CLINC150 и т.п.) шлют 150-151 опцию на choice
        self._mock_runtime_for_inference(n_rows=4, k=151)
        client = TestClient(app)
        options = [f"Вариант {j}" for j in range(151)]
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"q1": {"type": "choice", "instructions": "Выбор", "options": options}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(resp.json()["answers"]["q1"]["choice"], [str(j) for j in range(151)])

    def test_options_256_rejected_with_harness_marker(self):
        client = TestClient(app)
        options = [f"Вариант {j}" for j in range(256)]
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"q1": {"type": "choice", "instructions": "Выбор", "options": options}},
            },
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("options per choice exceed the server limit of 255", resp.json()["detail"])

    def test_single_option_rejected_with_harness_marker(self):
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"q1": {"type": "choice", "instructions": "Выбор", "options": ["Единственный"]}},
            },
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("a choice needs at least two options", resp.json()["detail"])

    def test_max_choices_env_limit_enforced(self):
        # RUDECIDER_MAX_CHOICES читается при импорте — патчим константу модуля
        orig = serve_app.MAX_CHOICES
        serve_app.MAX_CHOICES = 100
        try:
            client = TestClient(app)
            options = [f"Вариант {j}" for j in range(151)]
            resp = client.post(
                "/v1/systemone",
                json={
                    "state": "Контекст",
                    "questions": {"q1": {"type": "choice", "instructions": "Выбор", "options": options}},
                },
            )
            self.assertEqual(resp.status_code, 422)
            self.assertIn("options per choice exceed the server limit of 100", resp.json()["detail"])
        finally:
            serve_app.MAX_CHOICES = orig

    def test_criteria_non_string_values_rendered_as_json(self):
        self._mock_runtime_for_inference(k=4)
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {
                    "q1": {
                        "type": "choice",
                        "instructions": "Выбор",
                        "criteria": {"num": 5, "flag": True, "none": None, "text": "текст"},
                    }
                },
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        # Семантика System One: None-описание -> голый ключ; нестроковые
        # значения -> «ключ: JSON»; порядок — после канонизации по casefold.
        self.assertEqual(encoded_sample.options, ["flag: true", "none", "num: 5", "text: текст"])

    def test_noul_non_string_criteria_rendered(self):
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"q1": {"type": "noul", "criteria": [False, True]}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        self.assertEqual(encoded_sample.options, ["false", "true"])

    def test_jev_null_criteria_uses_keys(self):
        # Эталон System One: {"opt_a": null, "opt_b": null} — ключ = имя опции,
        # null-описание легально. Регресс 53c788f: рендерился "null"/"null" -> 400.
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"q1": {"type": "choice", "instructions": "Выбор",
                                      "criteria": {"opt_a": None, "opt_b": None}}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        self.assertEqual(encoded_sample.options, ["opt_a", "opt_b"])
        self.assertIn(resp.json()["answers"]["q1"]["choice"], ("opt_a", "opt_b"))

    def test_cfcolor_duplicate_values_disambiguated(self):
        # Одинаковые списки-описания у двух ключей: без ключей в тексте модель
        # не различает ветки; при дублях ключ включается в опцию
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"q1": {"type": "choice", "instructions": "Выбор",
                                      "criteria": {"item1": ["red", "blue"], "item2": ["red", "blue"]}}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        self.assertEqual(
            encoded_sample.options,
            ['item1: ["red", "blue"]', 'item2: ["red", "blue"]'],
        )

    def test_case_variant_and_empty_options_accepted(self):
        # GPQA "10 mW"/"10 MW" и Humicroedit "" — валидные опции бенчмарков;
        # строгий дубль-контракт на API-пути отключён (allow_loose_options)
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"units": {"type": "choice", "instructions": "Единица мощности",
                                          "options": ["10 mW", "10 MW"]}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        resp2 = client.post(
            "/v1/systemone",
            json={
                "state": "Контекст",
                "questions": {"edit": {"type": "choice", "instructions": "Какое слово удалить",
                                         "options": ["", "шутка"]}},
            },
        )
        self.assertEqual(resp2.status_code, 200)

    def test_null_instructions_and_state_accepted(self):
        # Дефолт спеки JSONContent = None: оба поля легально null
        self._mock_runtime_for_inference()
        from rudecider.contract import TASK_PROMPTS, TaskType

        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": None,
                "questions": {"q1": {"type": "choice", "instructions": None,
                                      "options": ["А", "Б"]}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        self.assertEqual(encoded_sample.instructions, TASK_PROMPTS[TaskType.CHOICE])
        self.assertEqual(encoded_sample.state, "")

    def test_noul_empty_and_null_criteria(self):
        # Спека: noul criteria может быть {} или {"false": null, "true": null}
        self._mock_runtime_for_inference()
        client = TestClient(app)
        for crit in ({}, {"false": None, "true": None}, None):
            resp = client.post(
                "/v1/systemone",
                json={
                    "state": "Контекст",
                    "questions": {"q1": {"type": "noul", "criteria": crit}},
                },
            )
            self.assertEqual(resp.status_code, 200, msg=f"criteria={crit}")
            encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
            self.assertEqual(encoded_sample.options, ["Нет", "Да"])

    def test_noul_string_criteria_accepted(self):
        # PhishNChips шлёт criteria строкой-описанием признака: Да-полюс
        # (регресс смоука тестировщика 17.10: 400 «must be a two-element list…»)
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/systemone",
            json={
                "state": "Письмо от support@paypa1-secure.com требует срочно подтвердить карту.",
                "questions": {
                    "sig_domain_mismatch": {
                        "type": "noul",
                        "criteria": "Домен отправителя имитирует бренд получателя",
                    }
                },
            },
        )
        self.assertEqual(resp.status_code, 200)
        encoded_sample = serve_app.encoder.encode_sample.call_args[0][0]
        self.assertEqual(encoded_sample.options, ["Нет", "Домен отправителя имитирует бренд получателя"])
        self.assertIsInstance(resp.json()["answers"]["sig_domain_mismatch"]["noul"], float)

    def test_budget_422_contains_capacity_marker(self):
        # capacity-фраза харнессов: несъёмные ёмкостные 422 -> unsupported, не error
        self._mock_runtime_for_inference()
        client = TestClient(app)
        # числовые атрибуты для сериализации detail (MagicMock не JSON-сериализуем)
        serve_app.encoder.layout = "v33"
        serve_app.encoder.max_state_tokens = 2048
        serve_app.encoder.max_option_tokens = 64
        serve_app.encoder.max_total_tokens = 2432
        serve_app.encoder.max_instruction_tokens = 288
        orig = getattr(serve_app.encoder.encode_sample, "side_effect", None)
        serve_app.encoder.encode_sample.side_effect = ValueError(
            "Task+Instruction is 654 tokens; exceeds max_instruction_tokens=288"
        )
        try:
            resp = client.post(
                "/v1/systemone",
                json={"state": "Контекст", "questions": {"q1": {"type": "noul"}}},
            )
            self.assertEqual(resp.status_code, 422)
            message = str(resp.json()["detail"].get("message", ""))
            self.assertIn("maximum context length", message)
        finally:
            serve_app.encoder.encode_sample.side_effect = orig

    def test_solo_path_chunks_large_requests(self):
        # Чанкование: задачи нарезаются на проходы <= MAX_BRANCHES_PASS веток,
        # выходы конкатенируются до _format_prediction
        self._mock_runtime_for_inference(n_rows=8, k=3)
        orig = serve_app.MAX_BRANCHES_PASS
        serve_app.MAX_BRANCHES_PASS = 4
        try:
            client = TestClient(app)
            questions = {
                f"q{i}": {"type": "choice", "instructions": f"Вопрос {i}", "options": ["А", "Б", "В"]}
                for i in range(3)
            }
            resp = client.post("/v1/systemone", json={"state": "Контекст", "questions": questions})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(len(resp.json()["answers"]), 3)
            # 3 задачи по 3 ветки при лимите 4 -> 3 отдельных прохода модели
            self.assertEqual(serve_app.model.call_count, 3)
        finally:
            serve_app.MAX_BRANCHES_PASS = orig

    def test_models_endpoint_reports_limits(self):
        serve_app.model.rudecider_config = {}
        serve_app.model.artifact_manifest = {}
        client = TestClient(app)
        resp = client.get("/v1/models")
        self.assertEqual(resp.status_code, 200)
        info = resp.json()["models"][0]
        self.assertEqual(info["max_choices"], serve_app.MAX_CHOICES)
        self.assertEqual(info["max_questions"], serve_app.MAX_QUESTIONS)
        self.assertEqual(info["max_total_options"], serve_app.MAX_TOTAL_OPTIONS)

    def test_batch_state_object_rendered(self):
        self._mock_runtime_for_inference()
        client = TestClient(app)
        resp = client.post(
            "/v1/batch",
            json={
                "requests": [
                    {"state": {"k": 1}, "questions": {"q1": {"type": "noul"}}},
                ]
            },
        )
        self.assertEqual(resp.status_code, 200)
        rendered = serve_app.encoder.encode_state_with_meta.call_args[0][0]
        self.assertEqual(rendered, '{"k": 1}')

    def test_internal_error_sanitized(self):
        client = TestClient(app)
        orig_side_effect = getattr(serve_app.encoder.encode_sample, "side_effect", None)
        serve_app.encoder.encode_sample.side_effect = RuntimeError("/etc/shadow private leaked path")
        try:
            resp = client.post(
                "/v1/systemone",
                json={
                    "state": "Контекст",
                    "questions": {
                        "q1": {"type": "choice", "options": ["А", "Б"]}
                    },
                },
            )
            self.assertEqual(resp.status_code, 500)
            detail = resp.json()["detail"]
            self.assertIn("Internal inference error. Reference ID:", detail)
            self.assertNotIn("/etc/shadow", detail)
        finally:
            serve_app.encoder.encode_sample.side_effect = orig_side_effect

    def test_noul_logit_bias_platt_calibration(self):
        import torch

        # При dz = -0.09 (p_yes = 0.488 при T=1.8328, b=0) отрицательный сдвиг
        # b = -0.8158 (порог 0.3905) переводит p_yes > 0.50 в обоих путях
        logits = torch.tensor([0.0, -0.09], dtype=torch.float32)
        probs = torch.softmax(logits, dim=-1)
        ans_b0, val_b0 = serve_app._format_prediction(
            task_type="noul",
            keys=["no", "yes"],
            logits_i=logits,
            probs_i=probs,
            noul_p_val=float(probs[1].item()),
            exp_score_val=0.0,
            temperature=1.8328,
            logit_bias=0.0,
        )
        ans_b, val_b = serve_app._format_prediction(
            task_type="noul",
            keys=["no", "yes"],
            logits_i=logits,
            probs_i=probs,
            noul_p_val=float(probs[1].item()),
            exp_score_val=0.0,
            temperature=1.8328,
            logit_bias=-0.8158,
        )
        self.assertLess(val_b0, 0.50)
        self.assertGreater(val_b, 0.50)
        self.assertAlmostEqual(ans_b["probabilities"]["no"] + ans_b["probabilities"]["yes"], 1.0, places=3)

    def test_e0b_exhaustive_window_grid_h0_and_h256(self):
        W = 2048
        stride = 1536
        max_w = 16
        max_len = 20 * W
        master_tokens = list(range(max_len + 100))

        # 1. H = 0: проверка граничных точек и полного перебора с шагом 17
        test_lengths = sorted(
            set(range(W, max_len + 1, 17))
            | {W, W + 1, W + 10, W + 383, W + 384, W + stride, 16 * W, 16 * W + 1, 20 * W}
        )
        for L in test_lengths:
            toks = master_tokens[:L]
            wins, covered, eff_h = serve_app._build_state_windows(
                full_state_tokens=toks,
                window_tokens=W,
                stride_tokens=stride,
                max_windows=max_w,
                chunking_enabled=True,
                header_tokens=0,
            )
            self.assertEqual(eff_h, 0)
            if L == W:
                self.assertEqual(len(wins), 1)
                self.assertEqual(covered, W)
                self.assertEqual(wins[0], toks)
            else:
                self.assertGreaterEqual(len(wins), 2)
                self.assertLessEqual(len(wins), max_w)
                for w in wins:
                    self.assertGreater(len(w), 0)
                    self.assertLessEqual(len(w), W)
                self.assertEqual(wins[0][0], toks[0])
                self.assertEqual(wins[-1][-1], toks[L - 1])
                # Строгое возрастание стартовых токенов
                starts = [w[0] for w in wins]
                self.assertEqual(starts, sorted(set(starts)))
                if L <= max_w * W:
                    self.assertEqual(covered, L, f"Gap detected at L={L}")
                else:
                    self.assertLess(covered, L, f"Expected truncation at L={L} > 16*W")

        # Проверка минимального числа окон k_needed: при L = W + stride (3584) ровно 2 окна, а при W + stride + 10 — 3 окна с равномерным перекрытием
        wins_2, cov_2, _ = serve_app._build_state_windows(
            master_tokens[: W + stride],
            window_tokens=W,
            stride_tokens=stride,
            max_windows=max_w,
            chunking_enabled=True,
            header_tokens=0,
        )
        self.assertEqual(len(wins_2), 2)
        self.assertEqual(cov_2, W + stride)

        # 2. H = 256 (header_plus_window с 1-токенным разделителем [999999])
        H = 256
        sep = [999999]
        W_body = W - H - len(sep)
        full_cov_limit = W + (max_w - 1) * W_body
        for L in [W + 1, W + 21, W + 500, 3584, 4039, 3 * W, 8389, 16721, full_cov_limit, full_cov_limit + 500]:
            toks = master_tokens[:L]
            wins_h, cov_h, eff_h = serve_app._build_state_windows(
                full_state_tokens=toks,
                window_tokens=W,
                stride_tokens=stride,
                max_windows=max_w,
                chunking_enabled=True,
                header_tokens=H,
                separator_tokens=sep,
            )
            self.assertEqual(eff_h, H)
            self.assertEqual(wins_h[0], toks[:W])
            for w in wins_h[1:]:
                self.assertLessEqual(len(w), W)
                self.assertEqual(w[:H], toks[:H])
                self.assertEqual(w[H : H + 1], sep)
            self.assertEqual(wins_h[-1][-1], toks[L - 1])
            if L <= full_cov_limit:
                self.assertEqual(cov_h, L)
            else:
                self.assertLess(cov_h, L)

        # 3. Явная проверка полевых длин RuDecisionBench v3 (LC и WK):
        #    отсутствие 88-98% дублирования и равномерность overlap == 255..256 токенов
        overlap_target = W_body - stride  # 1791 - 1536 = 255
        for L_field, expected_total_wins in [
            (2069, 2),
            (2079, 2),
            (2097, 2),
            (3100, 2),
            (4039, 3),
            (4700, 3),
            (8389, 6),
            (9200, 6),
            (16721, 11),
        ]:
            toks = master_tokens[:L_field]
            wins_f, cov_f, _ = serve_app._build_state_windows(
                full_state_tokens=toks,
                window_tokens=W,
                stride_tokens=stride,
                max_windows=max_w,
                chunking_enabled=True,
                header_tokens=H,
                separator_tokens=sep,
            )
            self.assertEqual(len(wins_f), expected_total_wins, f"Unexpected window count at L={L_field}")
            self.assertEqual(cov_f, L_field)
            intervals = [(0, W)]
            for w in wins_f[1:]:
                body = w[H + 1 :]
                intervals.append((body[0], body[-1] + 1))
            for idx_i in range(len(intervals) - 1):
                ov = intervals[idx_i][1] - intervals[idx_i + 1][0]
                self.assertIn(ov, (overlap_target, overlap_target + 1), f"Bad overlap {ov} at L={L_field}")

    def test_e0b_noul_logsumexp_mirror_symmetry(self):
        import torch
        from rudecider.contract import DecisionSample, TaskType

        sample = DecisionSample(
            id="s_noul",
            task_type=TaskType.NOUL,
            instructions="Разрешено ли действие?",
            state="Контекст",
            options=["Нет", "Да"],
            target=1,
            source="test",
            domain="test",
        )

        def _make_win(dz: float):
            logits = torch.tensor([0.0, dz], dtype=torch.float32)
            probs = torch.softmax(logits, dim=-1)
            return [{"logits": logits, "probabilities": probs, "noul_p_yes": probs[1], "expected_score": torch.tensor(0.0)}]

        # 4 нейтральных окна (dz=0) + 1 окно с разрешающей иголкой (+4.0) vs запретительной (-4.0)
        wins_pos = [_make_win(0.0) for _ in range(4)] + [_make_win(+4.0)]
        wins_neg = [_make_win(0.0) for _ in range(4)] + [_make_win(-4.0)]

        for mode in ("mean_logit", "inv_sqrt_m_logit", "sum_logit", "logsumexp_logit", "logsumexp_veto_logit", "spike_mean_logit"):
            agg_pos, diag_pos = serve_app._aggregate_window_outputs(wins_pos, [sample], agg_mode=mode, lse_tau=1.0)
            agg_neg, diag_neg = serve_app._aggregate_window_outputs(wins_neg, [sample], agg_mode=mode, lse_tau=1.0)
            p_pos = float(agg_pos[0]["noul_p_yes"].item())
            p_neg = float(agg_neg[0]["noul_p_yes"].item())
            self.assertGreater(p_pos, 0.5, f"{mode} failed on +4 needle")
            self.assertLess(p_neg, 0.5, f"{mode} failed on -4 needle")
            # Строгая зеркальная симметрия: p_yes(+4) + p_yes(-4) == 1.0
            self.assertAlmostEqual(p_pos + p_neg, 1.0, places=5, msg=f"Asymmetry in {mode}")
            self.assertEqual(diag_pos[0]["winning_window"], 4)
            self.assertEqual(diag_neg[0]["winning_window"], 4)

    def test_e0b_spike_mean_logit_invariants_and_oos_needle(self):
        import torch
        from rudecider.contract import DecisionSample, TaskType

        def _win(vals):
            t = torch.tensor(vals, dtype=torch.float32)
            p = torch.softmax(t, dim=-1)
            return [{"logits": t, "probabilities": p, "noul_p_yes": p[1] if len(vals) >= 2 else p[0], "expected_score": torch.tensor(0.0)}]

        # 1. NOUL M=2 tie edge case: зеркальная симметрия и правильный знак (не 0.5!)
        s_noul = DecisionSample(
            id="s_noul_m2", task_type=TaskType.NOUL, instructions="Разрешено?", state="s",
            options=["Нет", "Да"], target=1, source="t", domain="t",
        )
        ap, _ = serve_app._aggregate_window_outputs([_win([0.0, 0.0]), _win([0.0, 4.0])], [s_noul], agg_mode="spike_mean_logit", lse_tau=1.0)
        an, _ = serve_app._aggregate_window_outputs([_win([0.0, 0.0]), _win([0.0, -4.0])], [s_noul], agg_mode="spike_mean_logit", lse_tau=1.0)
        self.assertGreater(float(ap[0]["noul_p_yes"].item()), 0.7)
        self.assertLess(float(an[0]["noul_p_yes"].item()), 0.3)
        self.assertAlmostEqual(float(ap[0]["noul_p_yes"].item()) + float(an[0]["noul_p_yes"].item()), 1.0, places=5)

        # 2. CHOICE M=4: 3 пустых окна (OOS=+4.4) + 1 окно с иголкой (target=+3.6, OOS=+3.1)
        # logsumexp_logit проигрывает OOS, а spike_mean_logit выбирает target (индекс 1) без знания ключа OOS.
        s_choice = DecisionSample(
            id="s_ch", task_type=TaskType.CHOICE, instructions="Выберите", state="s",
            options=["OOS", "Target", "D2", "D3"], target=1, source="t", domain="t",
        )
        filler = _win([4.4, -1.5, -1.4, -1.5])
        needle = _win([3.1, 3.6, -3.3, -3.4])
        wins_known = [filler, needle, filler, filler]
        agg_lse, _ = serve_app._aggregate_window_outputs(wins_known, [s_choice], agg_mode="logsumexp_logit", lse_tau=1.0)
        agg_spk, _ = serve_app._aggregate_window_outputs(wins_known, [s_choice], agg_mode="spike_mean_logit", lse_tau=1.0)
        self.assertEqual(int(torch.argmax(agg_lse[0]["logits"]).item()), 0)  # баг logsumexp: OOS побеждает
        self.assertEqual(int(torch.argmax(agg_spk[0]["logits"]).item()), 1)  # spike_mean_logit: target побеждает

        # 3. Absent M=4: все 4 окна — filler -> OOS уверенно сохраняет победу и масштаб
        agg_abs, _ = serve_app._aggregate_window_outputs([filler] * 4, [s_choice], agg_mode="spike_mean_logit", lse_tau=1.0)
        self.assertEqual(int(torch.argmax(agg_abs[0]["logits"]).item()), 0)
        self.assertAlmostEqual(float(agg_abs[0]["logits"][0].item()), 4.4, places=4)

        # 4. Точная перестановочная инвариантность опций (0.0 дельта)
        perm = [2, 0, 3, 1]
        wins_perm = [_win([w[0]["logits"][j].item() for j in perm]) for w in wins_known]
        agg_perm, _ = serve_app._aggregate_window_outputs(wins_perm, [s_choice], agg_mode="spike_mean_logit", lse_tau=1.0)
        expected_perm = torch.tensor([agg_spk[0]["logits"][j].item() for j in perm])
        self.assertTrue(torch.allclose(agg_perm[0]["logits"], expected_perm, atol=1e-6))

    def test_e0b_v2_veto_and_joint_salient_window(self):
        import torch
        from rudecider.contract import DecisionSample, TaskType

        sample = DecisionSample(
            id="s_conj",
            task_type=TaskType.CHOICE,
            instructions="Какой поставщик соответствует регламенту?",
            state="Контекст",
            options=["Поставщик Альфа (Новосибирск)", "Поставщик Бета (Казань)", "Поставщик Гамма"],
            target=1,
            source="test",
            domain="test",
        )

        # Окно 0: Альфа жёстко дисквалифицирован (-3.5), Бета умеренно подходит (+2.5)
        # Окно 1: Альфа локально выглядит отлично (+4.5 -> centered +3.5), Бета положительна (+1.5 -> centered +0.5)
        w0 = [{"logits": torch.tensor([-3.5, 2.5, 1.0]), "probabilities": torch.zeros(3), "noul_p_yes": torch.tensor(0.0), "expected_score": torch.tensor(0.0)}]
        w1 = [{"logits": torch.tensor([4.5, 1.5, -3.0]), "probabilities": torch.zeros(3), "noul_p_yes": torch.tensor(0.0), "expected_score": torch.tensor(0.0)}]

        agg_lse, diag_lse = serve_app._aggregate_window_outputs([w0, w1], [sample], agg_mode="logsumexp_logit", lse_tau=1.0)
        agg_veto, diag_veto = serve_app._aggregate_window_outputs([w0, w1], [sample], agg_mode="logsumexp_veto_logit", lse_tau=1.0)
        self.assertTrue(diag_lse[0]["window_conflict"])
        self.assertTrue(diag_veto[0]["window_conflict"])
        # Чистый logsumexp ошибочно выбирает Альфу (индекс 0), а logsumexp_veto_logit учитывает вето и выбирает Бету (индекс 1)
        self.assertEqual(int(torch.argmax(agg_lse[0]["logits"]).item()), 0)
        self.assertEqual(int(torch.argmax(agg_veto[0]["logits"]).item()), 1)

        # Проверка _build_joint_salient_window: детерминизм, падежная устойчивость и хронологический порядок
        class _DummyEnc:
            def __init__(self, block_texts):
                self._block_texts = block_texts

            def _encode(self, text):
                return [len(text)]

            def _decode(self, token_ids):
                for b_id, b_txt in self._block_texts.items():
                    if b_id in token_ids:
                        return b_txt
                return "фоновый шум без ключевых слов"

        # 10 блоков по 16 токенов, окно вмещает H=16 + 4 блока по 16 = 80 токенов
        full_toks = list(range(16 + 10 * 16))
        # В блоке 2 (токены 48..63) лежит правило про «в Новосибирске», в блоке 7 (токены 128..143) — факт про «в Казани»
        dummy_enc = _DummyEnc({
            50: "Регламент запрещает закупки в Новосибирске при превышении лимита.",
            130: "Поставщик Бета базируется в Казани и прошёл проверку.",
        })
        w_joint_1 = serve_app._build_joint_salient_window(
            full_state_tokens=full_toks,
            window_tokens=80,
            header_tokens=16,
            separator_tokens=[],
            samples=[sample],
            enc=dummy_enc,
            window_outputs=[w0, w1],
            block_size=16,
        )
        w_joint_2 = serve_app._build_joint_salient_window(
            full_state_tokens=full_toks,
            window_tokens=80,
            header_tokens=16,
            separator_tokens=[],
            samples=[sample],
            enc=dummy_enc,
            window_outputs=[w0, w1],
            block_size=16,
        )
        self.assertEqual(w_joint_1, w_joint_2)
        self.assertEqual(len(w_joint_1), 80)
        self.assertIn(50, w_joint_1)
        self.assertIn(130, w_joint_1)
        # Так как full_toks = list(range(176)) строго возрастает по позициям документа,
        # сохранение хронологического порядка блоков эквивалентно монотонности ID токенов;
        # дополнительно проверяем, что блок с правилом (50) стоит строго раньше блока с фактом (130).
        self.assertEqual(w_joint_1, sorted(w_joint_1))
        self.assertLess(w_joint_1.index(50), w_joint_1.index(130))

    def test_e0b_systemone_and_batch_multi_window_and_noop(self):
        import torch

        orig_chunking = serve_app.STATE_CHUNKING_ENABLED
        orig_agg = serve_app.CHUNK_AGG_MODE
        orig_joint = serve_app.CHUNK_JOINT_ENABLED
        orig_calib = serve_app.calibration
        try:
            serve_app.STATE_CHUNKING_ENABLED = True
            serve_app.CHUNK_AGG_MODE = "logsumexp_logit"
            serve_app.CHUNK_JOINT_ENABLED = False
            serve_app.calibration = {"T": {"choice": 1.2, "noul": 1.5, "score": 1.0}, "bias": {}}
            serve_app.encoder.sample_state_cap.return_value = 4
            serve_app.encoder.max_state_tokens = 4
            serve_app.encoder._encode.return_value = [99]

            def _fake_encode_sample(sample, state_tokens=None, truncate_instructions=False):
                m = MagicMock()
                m.diagnostics = {
                    "state_tokens_used": len(state_tokens) if state_tokens is not None else 2,
                    "state_tokens_original": len(state_tokens) if state_tokens is not None else 2,
                    "state_truncated": False,
                }
                m.state_tokens = list(state_tokens) if state_tokens is not None else [1, 2]
                return m

            def _fake_collate(encoded_list):
                # Передаём маркер иголки (токен 777) в тензор батча
                has_needle = [1 if 777 in getattr(e, "state_tokens", []) else 0 for e in encoded_list]
                return {"input_ids": torch.tensor([[x, 1] for x in has_needle], dtype=torch.long)}

            def _fake_model(**batch):
                ids = batch["input_ids"][:, 0]
                logits_rows = []
                for flag in ids.tolist():
                    if flag == 1:
                        logits_rows.append([0.0, 5.0])
                    else:
                        logits_rows.append([0.2, 0.0])
                logits = torch.tensor(logits_rows, dtype=torch.float32)
                probs = torch.softmax(logits, dim=-1)
                return {
                    "logits": logits,
                    "probabilities": probs,
                    "noul_p_yes": probs[:, 1],
                    "expected_score": probs[:, 1],
                }

            serve_app.encoder.encode_sample.side_effect = _fake_encode_sample
            serve_app.encoder.collate_batch.side_effect = _fake_collate
            serve_app.model.side_effect = _fake_model

            client = TestClient(app)

            # 1. Короткий запрос (L = 3 <= W = 4): M = 1 (no-op, calibrated=True)
            serve_app.encoder.tokenize_state_full.return_value = [10, 20, 777]
            resp_short = client.post(
                "/v1/systemone",
                json={"state": "short", "questions": {"q1": {"type": "noul"}}},
            )
            self.assertEqual(resp_short.status_code, 200)
            d_short = resp_short.json()["diagnostics"]["q1"]
            self.assertFalse(d_short["state_chunked"])
            self.assertEqual(d_short["state_windows"], 1)
            self.assertTrue(d_short["calibrated"])
            self.assertTrue(d_short["calibrated_single_window_scale"])

            # 2. Длинный запрос (L = 7 > W = 4) с иголкой 777 в хвосте: M = 2, иголка найдена
            serve_app.encoder.tokenize_state_full.return_value = [1, 2, 3, 4, 5, 6, 777]
            resp_long = client.post(
                "/v1/systemone",
                json={"state": "long_state", "questions": {"q1": {"type": "noul"}}},
            )
            self.assertEqual(resp_long.status_code, 200)
            body_long = resp_long.json()
            self.assertGreater(body_long["answers"]["q1"]["noul"], 0.70)
            d_long = body_long["diagnostics"]["q1"]
            self.assertTrue(d_long["state_chunked"])
            self.assertEqual(d_long["state_windows"], 2)
            self.assertEqual(d_long["state_coverage_ratio"], 1.0)
            self.assertFalse(d_long["state_truncated"])
            self.assertTrue(d_long["calibrated"])
            self.assertFalse(d_long["calibrated_single_window_scale"])
            self.assertEqual(d_long["winning_window"], 1)
            self.assertEqual(len(d_long["window_argmax"]), 2)
            self.assertFalse(d_long["chunk_joint_used"])

            # 3. Побитовая эквивалентность /v1/systemone(M>1) == /v1/batch(M>1)
            resp_batch = client.post(
                "/v1/batch",
                json={"requests": [{"state": "long_state", "questions": {"q1": {"type": "noul"}}}]},
            )
            self.assertEqual(resp_batch.status_code, 200)
            self.assertEqual(body_long["answers"], resp_batch.json()["results"][0]["answers"])

            # 4. То же с включённым CHUNK_JOINT_ENABLED=True
            serve_app.CHUNK_JOINT_ENABLED = True
            resp_long_j = client.post(
                "/v1/systemone",
                json={"state": "long_state", "questions": {"q1": {"type": "noul"}}},
            )
            self.assertEqual(resp_long_j.status_code, 200)
            self.assertTrue(resp_long_j.json()["diagnostics"]["q1"]["chunk_joint_used"])
            resp_batch_j = client.post(
                "/v1/batch",
                json={"requests": [{"state": "long_state", "questions": {"q1": {"type": "noul"}}}]},
            )
            self.assertEqual(resp_batch_j.status_code, 200)
            self.assertEqual(resp_long_j.json()["answers"], resp_batch_j.json()["results"][0]["answers"])
        finally:
            serve_app.STATE_CHUNKING_ENABLED = orig_chunking
            serve_app.CHUNK_AGG_MODE = orig_agg
            serve_app.CHUNK_JOINT_ENABLED = orig_joint
            serve_app.calibration = orig_calib

    def test_e0b_batch_multi_window_respects_branch_limit(self):
        import torch

        orig_chunking = serve_app.STATE_CHUNKING_ENABLED
        orig_joint = serve_app.CHUNK_JOINT_ENABLED
        orig_max_b = serve_app.MAX_BRANCHES_PASS
        orig_calib = serve_app.calibration
        try:
            serve_app.STATE_CHUNKING_ENABLED = True
            serve_app.CHUNK_JOINT_ENABLED = False
            serve_app.MAX_BRANCHES_PASS = 4
            serve_app.calibration = {"T": {"choice": 1.4, "noul": 1.6, "score": 1.1}, "bias": {}}
            serve_app.encoder.sample_state_cap.return_value = 4
            serve_app.encoder.max_state_tokens = 4
            serve_app.encoder._encode.return_value = [99]
            serve_app.encoder.tokenize_state_full.return_value = [1, 2, 3, 4, 5, 6, 777]

            def _fake_encode_sample(sample, state_tokens=None, truncate_instructions=False):
                m = MagicMock()
                m.diagnostics = {
                    "state_tokens_used": len(state_tokens) if state_tokens is not None else 4,
                    "state_tokens_original": len(state_tokens) if state_tokens is not None else 4,
                    "state_truncated": False,
                }
                m.state_tokens = list(state_tokens) if state_tokens is not None else [1, 2, 3, 4]
                return m

            def _fake_collate(encoded_list):
                has_needle = [1 if 777 in getattr(e, "state_tokens", []) else 0 for e in encoded_list]
                return {"input_ids": torch.tensor([[x, 1] for x in has_needle], dtype=torch.long)}

            def _fake_model(**batch):
                ids = batch["input_ids"][:, 0]
                rows = []
                for flag in ids.tolist():
                    if flag == 1:
                        rows.append([0.1, 0.2, 4.0])
                    else:
                        rows.append([0.5, 0.2, 0.1])
                logits = torch.tensor(rows, dtype=torch.float32)
                probs = torch.softmax(logits, dim=-1)
                return {
                    "logits": logits,
                    "probabilities": probs,
                    "noul_p_yes": probs[:, 1],
                    "expected_score": probs[:, 1] + 2.0 * probs[:, 2],
                }

            serve_app.encoder.encode_sample.side_effect = _fake_encode_sample
            serve_app.encoder.collate_batch.side_effect = _fake_collate
            serve_app.model.side_effect = _fake_model

            client = TestClient(app)
            questions = {
                f"q{i}": {"type": "choice", "instructions": f"Вопрос {i}", "options": ["А", "Б", "В"]}
                for i in range(3)
            }
            serve_app.model.reset_mock()
            resp_batch = client.post(
                "/v1/batch",
                json={"requests": [{"state": "long_doc", "questions": questions}], "max_branches_per_batch": 16},
            )
            self.assertEqual(resp_batch.status_code, 200)
            # 2 окна x 3 чанка (по 1 задаче из 3 опций при лимите 4) = 6 вызовов модели
            self.assertEqual(serve_app.model.call_count, 6)

            serve_app.model.reset_mock()
            resp_solo = client.post(
                "/v1/systemone",
                json={"state": "long_doc", "questions": questions},
            )
            self.assertEqual(resp_solo.status_code, 200)
            self.assertEqual(serve_app.model.call_count, 6)
            self.assertEqual(resp_batch.json()["results"][0]["answers"], resp_solo.json()["answers"])
        finally:
            serve_app.STATE_CHUNKING_ENABLED = orig_chunking
            serve_app.CHUNK_JOINT_ENABLED = orig_joint
            serve_app.MAX_BRANCHES_PASS = orig_max_b
            serve_app.calibration = orig_calib


class TestDecodeTokensSafeRealEncoder(unittest.TestCase):
    """Регрессионные тесты `_decode_tokens_safe` и `_build_joint_salient_window` на реальном ContextIndependentEncoder."""

    @classmethod
    def setUpClass(cls):
        from pathlib import Path
        from transformers import AutoTokenizer
        from rudecider.model.encoder_context import ContextIndependentEncoder

        raw_dir = os.environ.get("RUDECIDER_TEST_BASE_MODEL", "").strip()
        model_dir = Path(raw_dir) if raw_dir else None
        if model_dir is None or not model_dir.is_dir():
            raise unittest.SkipTest("Локальный токенизатор не задан (RUDECIDER_TEST_BASE_MODEL)")
        cls.tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        cls.enc = ContextIndependentEncoder(cls.tok, max_state_tokens=2048, max_option_tokens=64)

    def test_decode_tokens_safe_works_with_real_context_independent_encoder(self):
        # У ContextIndependentEncoder токенизатор хранится в `enc.tok`, а не `enc.tokenizer`.
        self.assertFalse(hasattr(self.enc, "tokenizer"))
        self.assertTrue(hasattr(self.enc, "tok"))
        tids = self.enc._encode("контроль 250")
        decoded = serve_app._decode_tokens_safe(self.enc, tids)
        self.assertEqual(decoded, "контроль 250")

    def test_joint_salient_window_uses_decoded_stems_on_real_encoder(self):
        from unittest.mock import patch

        DecisionSample = serve_app.DecisionSample
        TaskType = serve_app.TaskType

        header = "РЕГЛАМЕНТ: определите статус.\n"
        # Много однотипных отвлекающих блоков без целевой основы слова, чтобы целевой блок мог победить
        # ТОЛЬКО за счёт морфологических стемов s4/s5/s6 из `_decode_tokens_safe` (в запросе и тексте
        # намеренно разные падежные окончания и регистр, так что сырые BPE token ID не совпадают).
        filler = "\n".join(
            f"Запись {1000 + i}: стандартная отгрузка обычной партии без особых условий и без отклонений по маршруту."
            for i in range(140)
        )
        # Целевая строка в середине (не попадает в границы четвертей секций, если у неё нулевой скор):
        # В запросе: «КАРАНТИННЫМ ГИДРОГРАФАМ», в тексте: «карантинного гидрографа» — разные BPE-токены,
        # но совпадают нижнерегистровые 4/5/6-буквенные стемы «карант» и «гидрог»!
        target_line = "Запись 9999: особая пометка для карантинного гидрографа, требуется срочный осмотр."
        lines = filler.splitlines()
        # Ставим не в начало секции (секции начинаются с 0, 1/4, 2/4, 3/4), чтобы при счёте 0 блок не прошёл по tie-break
        ins = int(len(lines) * 0.42)
        doc = header + "\n".join(lines[:ins] + [target_line] + lines[ins:])
        full_toks = self.enc._encode(doc)
        self.assertGreater(len(full_toks), 2600)

        sample = DecisionSample(
            id="u1",
            task_type=TaskType.CHOICE,
            state=doc,
            instructions="Нужна ли изоляция КАРАНТИННЫМ ГИДРОГРАФАМ?",
            options=["Нет", "Да"],
            target=1,
            source="unit_test",
            domain="unit_test",
        )
        sep = self.enc._encode("\n")

        # 1. При старом сломанном декодере (возвращает "") целевой блок не должен быть отобран
        with patch.object(serve_app, "_decode_tokens_safe", return_value=""):
            broken_toks = serve_app._build_joint_salient_window(
                full_state_tokens=full_toks,
                window_tokens=640,
                header_tokens=32,
                separator_tokens=sep,
                samples=[sample],
                enc=self.enc,
                window_outputs=None,
            )
        broken_text = self.tok.decode(broken_toks, skip_special_tokens=True)
        self.assertNotIn("карантинного гидрографа", broken_text)

        # 2. С исправленным `_decode_tokens_safe` (`enc.tok`) целевой блок обязан попасть в `joint`
        fixed_toks = serve_app._build_joint_salient_window(
            full_state_tokens=full_toks,
            window_tokens=640,
            header_tokens=32,
            separator_tokens=sep,
            samples=[sample],
            enc=self.enc,
            window_outputs=None,
        )
        fixed_text = self.tok.decode(fixed_toks, skip_special_tokens=True)
        self.assertIn("карантинного гидрографа", fixed_text)


class ReleaseHardeningTests(unittest.TestCase):
    """Тесты релизного харденинга (SPEC §2, §5.1–§5.3): raw_logits, fork_cache_active, лимиты, base SHA."""

    def setUp(self):
        self.orig_model = serve_app.model
        self.orig_encoder = serve_app.encoder
        self.orig_ready = serve_app.runtime_ready
        self.orig_fork = serve_app.fork_runner
        self.orig_calib = serve_app.calibration
        self.orig_max_chars = serve_app.MAX_STATE_CHARS
        serve_app.model = MagicMock()
        serve_app.model.rudecider_config = {"num_layers": 20, "encoder_mode": "context_independent_v32"}
        serve_app.model.artifact_manifest = {
            "choice_head": {"sha256": "a" * 64},
            "lora_adapter": {"tree_sha256": "b" * 64},
        }
        serve_app.encoder = MagicMock()
        serve_app.encoder.encode_state_with_meta.return_value = ([10, 20], 2)
        serve_app.encoder.encode_sample.return_value = {"input_ids": [1, 2]}
        serve_app.fork_runner = None
        serve_app.calibration = None
        serve_app.runtime_ready = True

    def tearDown(self):
        serve_app.model = self.orig_model
        serve_app.encoder = self.orig_encoder
        serve_app.runtime_ready = self.orig_ready
        serve_app.fork_runner = self.orig_fork
        serve_app.calibration = self.orig_calib
        serve_app.MAX_STATE_CHARS = self.orig_max_chars

    def test_release_defaults_in_module(self):
        # В чистой среде (без переопределения env) дефолты должны совпадать с SPEC §5.3 и E0b фиксом
        if "RUDECIDER_MAX_STATE_CHARS" not in os.environ:
            self.assertEqual(serve_app.MAX_STATE_CHARS, 524288)
        if "RUDECIDER_CHUNK_AGG" not in os.environ:
            self.assertEqual(serve_app.CHUNK_AGG_MODE, "spike_mean_logit")

    def test_empty_questions_still_enforces_max_state_chars(self):
        serve_app.MAX_STATE_CHARS = 1024
        client = TestClient(app)
        resp = client.post("/v1/systemone", json={"state": "x" * 1025, "questions": {}})
        self.assertEqual(resp.status_code, 422)
        self.assertIn("1024", resp.json()["detail"])

    def test_health_and_models_expose_fork_cache_active(self):
        client = TestClient(app)
        serve_app.fork_runner = None
        h_off = client.get("/health").json()
        m_off = client.get("/v1/models").json()["models"][0]
        self.assertIs(h_off["fork_cache_active"], False)
        self.assertIs(m_off["fork_cache_active"], False)
        self.assertEqual(h_off["max_state_chars"], serve_app.MAX_STATE_CHARS)
        self.assertEqual(h_off["chunk_agg"], serve_app.CHUNK_AGG_MODE)

        serve_app.fork_runner = MagicMock()
        h_on = client.get("/health").json()
        m_on = client.get("/v1/models").json()["models"][0]
        self.assertIs(h_on["fork_cache_active"], True)
        self.assertIs(m_on["fork_cache_active"], True)

    def test_systemone_exports_pre_temperature_raw_logits_compatible_with_capture(self):
        import torch

        import math

        # Три вопроса: choice (K=3), noul (K=2), score (K=3)
        raw_tensor = torch.tensor(
            [
                [1.25, -0.5, 2.75],
                [-1.0, 2.0, float("-inf")],
                [-0.25, 0.75, 1.5],
            ],
            dtype=torch.float32,
        )
        probs_tensor = torch.softmax(raw_tensor, dim=-1)
        serve_app.encoder.collate_batch.return_value = {"input_ids": torch.tensor([[1, 2]])}
        serve_app.model.return_value = {
            "logits": raw_tensor,
            "probabilities": probs_tensor,
            "noul_p_yes": torch.tensor([0.5, float(probs_tensor[1, 1]), 0.5]),
            "expected_score": torch.tensor([0.0, 0.0, float(probs_tensor[2, 1] + 2.0 * probs_tensor[2, 2])]),
        }

        payload = {
            "state": "Тестовый контекст.",
            "questions": {
                "q_choice": {
                    "type": "choice",
                    "instructions": "Выберите категорию",
                    "options": {"z_key": "Второй", "a_key": "Первый", "m_key": "Третий"},
                },
                "q_noul": {
                    "type": "noul",
                    "instructions": "Подтверждено ли?",
                },
                "q_score": {
                    "type": "score",
                    "instructions": "Оцените",
                    "criteria": ["Низкий", "Средний", "Высокий"],
                },
            },
        }
        client = TestClient(app)

        serve_app.calibration = None
        r_t1 = client.post("/v1/systemone", json=payload)
        self.assertEqual(r_t1.status_code, 200)
        d_t1 = r_t1.json()

        serve_app.calibration = {"T": {"choice": 2.0, "noul": 1.5, "score": 1.8}, "bias": {}}
        r_cal = client.post("/v1/systemone", json=payload)
        self.assertEqual(r_cal.status_code, 200)
        d_cal = r_cal.json()

        for q_name, task_type in (("q_choice", "choice"), ("q_noul", "noul"), ("q_score", "score")):
            rl_t1 = d_t1["diagnostics"][q_name]["raw_logits"]
            rl_cal = d_cal["diagnostics"][q_name]["raw_logits"]
            # raw_logits обязаны быть побитово неизменны при изменении T и совпадать по ключам с probabilities
            self.assertEqual(rl_t1, rl_cal)
            self.assertEqual(list(rl_t1.keys()), list(d_t1["answers"][q_name]["probabilities"].keys()))
            # Проверяем, что softmax(raw_logits / T) воспроизводит probabilities сервера
            temp = float(serve_app.calibration["T"][task_type])
            scaled = [float(v) / temp for v in rl_cal.values()]
            mx = max(scaled)
            exps = [math.exp(x - mx) for x in scaled]
            denom = math.fsum(exps)
            for key, e_val in zip(rl_cal.keys(), exps):
                self.assertAlmostEqual(
                    e_val / denom,
                    d_cal["answers"][q_name]["probabilities"][key],
                    places=3,
                )
        # При T != 1 вероятности действительно сгладились (не совпадают с T=1)
        self.assertNotEqual(
            d_t1["answers"]["q_choice"]["probabilities"],
            d_cal["answers"]["q_choice"]["probabilities"],
        )

    def test_base_model_safetensors_identity_fail_closed(self):
        import tempfile
        from pathlib import Path
        from rudecider.artifacts import (
            verify_base_model_identity,
            verify_checkpoint_manifest,
            write_checkpoint_manifest,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base_model"
            meta_dir = base_dir / ".cache" / "huggingface" / "download"
            meta_dir.mkdir(parents=True)
            (base_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
            (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            weights_file = base_dir / "model.safetensors-00001-of-00001.safetensors"
            weights_file.write_bytes(b"HEADER_FAKE_SAFETENSORS_WEIGHTS_1234567890")
            (base_dir / "model.safetensors.index.json").write_text(
                '{"weight_map": {"model.norm.weight": "model.safetensors-00001-of-00001.safetensors"}}',
                encoding="utf-8",
            )
            rev = "2fc06364715b967f1860aea9cf38778875588b17"
            (meta_dir / "config.json.metadata").write_text(f"{rev}\netag\n123\n", encoding="utf-8")

            ckpt_dir = root / "ckpt"
            (ckpt_dir / "lora_adapter").mkdir(parents=True)
            (ckpt_dir / "rudecider_config.json").write_text('{"num_layers": 20}', encoding="utf-8")
            (ckpt_dir / "choice_head.pt").write_bytes(b"HEAD_BYTES")
            (ckpt_dir / "lora_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
            (ckpt_dir / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"LORA_BYTES")

            manifest = write_checkpoint_manifest(ckpt_dir, base_model_path=base_dir)
            self.assertEqual(manifest["base_model"]["revision"], rev)
            self.assertIn(
                "model.safetensors-00001-of-00001.safetensors",
                manifest["base_model"]["identity_files"],
            )

            # 1. Валидная база проходит проверку
            verified = verify_checkpoint_manifest(ckpt_dir, strict=True, base_model_path=base_dir)
            self.assertEqual(verified["base_model"]["revision"], rev)

            # 2. Порча 1 байта .safetensors (при той же длине) -> RuntimeError (fail-closed)
            orig_bytes = weights_file.read_bytes()
            weights_file.write_bytes(b"X" + orig_bytes[1:])
            with self.assertRaises(RuntimeError):
                verify_checkpoint_manifest(ckpt_dir, strict=True, base_model_path=base_dir)

            # 3. Удаление .safetensors -> FileNotFoundError (fail-closed)
            weights_file.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_base_model_identity(manifest, base_dir, strict=True)

            # 4. Несуществующий путь базы -> FileNotFoundError (fail-closed)
            with self.assertRaises(FileNotFoundError):
                verify_base_model_identity(manifest, root / "missing_base", strict=True)

            # 5. Удалённая секция base_model/identity_files в релизном манифесте (weights_only=True)
            # или при require_base_identity=True -> RuntimeError (fail-closed)
            stripped_release = dict(manifest)
            stripped_release["extra"] = {"weights_only": True}
            stripped_release.pop("base_model", None)
            with self.assertRaises(RuntimeError):
                verify_base_model_identity(stripped_release, base_dir, strict=True)

            empty_id_manifest = dict(manifest)
            empty_id_manifest["base_model"] = {"revision": rev, "identity_files": {}}
            with self.assertRaises(RuntimeError):
                verify_base_model_identity(empty_id_manifest, base_dir, strict=True, require_base_identity=True)

            no_weights_manifest = dict(manifest)
            no_weights_manifest["base_model"] = {
                "revision": rev,
                "identity_files": {"config.json": manifest["base_model"]["identity_files"]["config.json"]},
            }
            with self.assertRaises(RuntimeError):
                verify_base_model_identity(no_weights_manifest, base_dir, strict=True, require_base_identity=True)

    def test_calibration_json_manifest_fail_closed(self):
        import json
        import tempfile
        from pathlib import Path
        from rudecider.artifacts import (
            MANIFEST_NAME,
            verify_checkpoint_manifest,
            write_checkpoint_manifest,
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            (ckpt_dir / "lora_adapter").mkdir(parents=True)
            (ckpt_dir / "rudecider_config.json").write_text('{"num_layers": 20}', encoding="utf-8")
            (ckpt_dir / "choice_head.pt").write_bytes(b"HEAD_BYTES")
            (ckpt_dir / "lora_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
            (ckpt_dir / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"LORA_BYTES")
            calib_file = ckpt_dir / "calibration.json"
            calib_file.write_text('{"T": {"choice": 1.0}}', encoding="utf-8")

            manifest = write_checkpoint_manifest(ckpt_dir, extra={"weights_only": True})
            self.assertIn("calibration", manifest)
            verify_checkpoint_manifest(ckpt_dir, strict=True)

            # Порча calibration.json -> fail-closed RuntimeError
            calib_file.write_text('{"T": {"choice": 2.0}}', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_checkpoint_manifest(ckpt_dir, strict=True)

            # Удаление секции calibration из release-манифеста при наличии calibration.json -> RuntimeError
            calib_file.write_text('{"T": {"choice": 1.0}}', encoding="utf-8")
            stripped = dict(manifest)
            stripped.pop("calibration", None)
            (ckpt_dir / MANIFEST_NAME).write_text(json.dumps(stripped), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_checkpoint_manifest(ckpt_dir, strict=True)

            # Совместное удаление секции calibration И самого calibration.json в release-манифесте -> RuntimeError
            calib_file.unlink()
            with self.assertRaises(RuntimeError):
                verify_checkpoint_manifest(ckpt_dir, strict=True)

            # Восстанавливаем calibration, но удаляем секцию lora_adapter и подменяем адаптер -> RuntimeError
            calib_file.write_text('{"T": {"choice": 1.0}}', encoding="utf-8")
            stripped_lora = dict(manifest)
            stripped_lora.pop("lora_adapter", None)
            (ckpt_dir / MANIFEST_NAME).write_text(json.dumps(stripped_lora), encoding="utf-8")
            (ckpt_dir / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"TAMPERED_LORA")
            with self.assertRaises(RuntimeError):
                verify_checkpoint_manifest(ckpt_dir, strict=True)

            # Совместное удаление секции lora_adapter И каталога lora_adapter/ в release-манифесте -> RuntimeError
            import shutil
            shutil.rmtree(ckpt_dir / "lora_adapter")
            with self.assertRaises(RuntimeError):
                verify_checkpoint_manifest(ckpt_dir, strict=True)

            # Попытка path-redirection в манифесте (choice_head.path -> rudecider_config.json) -> RuntimeError
            (ckpt_dir / "lora_adapter").mkdir(parents=True)
            (ckpt_dir / "lora_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
            (ckpt_dir / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"LORA_BYTES")
            clean_manifest = write_checkpoint_manifest(ckpt_dir, extra={"weights_only": True})
            redirected = dict(clean_manifest)
            redirected["choice_head"] = dict(clean_manifest["config"])
            (ckpt_dir / MANIFEST_NAME).write_text(json.dumps(redirected), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_checkpoint_manifest(ckpt_dir, strict=True)

            # Удаление calibration + calibration.json + маркера extra.weights_only при require_calibration=True -> RuntimeError
            no_marker = dict(clean_manifest)
            no_marker["extra"] = {}
            no_marker.pop("calibration", None)
            (ckpt_dir / MANIFEST_NAME).write_text(json.dumps(no_marker), encoding="utf-8")
            calib_file.unlink()
            with self.assertRaises(RuntimeError):
                verify_checkpoint_manifest(ckpt_dir, strict=True, require_calibration=True, require_lora_adapter=True)

    def test_detect_runtime_precision(self):
        import torch
        from torch import nn

        class _M:
            def __init__(self, dtype):
                self.backbone = nn.Linear(2, 2, dtype=dtype)

        self.assertEqual(serve_app._detect_runtime_precision(_M(torch.float32), "cpu"), "fp32_encoder_fp32_head")
        self.assertEqual(serve_app._detect_runtime_precision(_M(torch.float16), "mps"), "fp16_encoder_fp32_head")
        self.assertEqual(serve_app._detect_runtime_precision(_M(torch.bfloat16), "cuda"), "bf16_encoder_fp32_head")
        self.assertEqual(serve_app._detect_runtime_precision(object(), "cpu"), "fp32_encoder_fp32_head")
        self.assertEqual(serve_app._detect_runtime_precision(object(), "mps"), "fp16_encoder_fp32_head")

    def test_base_model_identity_rejects_stripped_or_malformed_sha256(self):
        import tempfile
        from pathlib import Path
        from rudecider.artifacts import verify_base_model_identity, write_checkpoint_manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            base_dir.mkdir()
            (base_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
            (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (base_dir / "model.safetensors-00001-of-00001.safetensors").write_bytes(b"WEIGHT_SHARD")
            (base_dir / "model.safetensors.index.json").write_text(
                '{"weight_map": {"model.norm.weight": "model.safetensors-00001-of-00001.safetensors"}}',
                encoding="utf-8",
            )

            ckpt_dir = root / "ckpt"
            (ckpt_dir / "lora_adapter").mkdir(parents=True)
            (ckpt_dir / "rudecider_config.json").write_text('{"num_layers": 20}', encoding="utf-8")
            (ckpt_dir / "choice_head.pt").write_bytes(b"HEAD")
            (ckpt_dir / "lora_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
            (ckpt_dir / "lora_adapter" / "adapter_model.safetensors").write_bytes(b"LORA")
            (ckpt_dir / "calibration.json").write_text('{"T": {"choice": 1.0, "noul": 1.0, "score": 1.0}}', encoding="utf-8")

            manifest = write_checkpoint_manifest(ckpt_dir, base_model_path=base_dir, extra={"weights_only": True})
            res = verify_base_model_identity(manifest, base_dir, strict=True, require_base_identity=True)
            self.assertEqual(res["verified_files"], 5)

            # Удаление поля sha256 у safetensors-шарда -> fail-closed RuntimeError (никакого тихого continue)
            import copy
            m_no_sha = copy.deepcopy(manifest)
            m_no_sha["base_model"]["identity_files"]["model.safetensors-00001-of-00001.safetensors"].pop("sha256")
            with self.assertRaises(RuntimeError):
                verify_base_model_identity(m_no_sha, base_dir, strict=True, require_base_identity=True)

            # Невалидный формат sha256 -> RuntimeError
            m_bad_hex = copy.deepcopy(manifest)
            m_bad_hex["base_model"]["identity_files"]["config.json"]["sha256"] = "not_a_64_char_hex"
            with self.assertRaises(RuntimeError):
                verify_base_model_identity(m_bad_hex, base_dir, strict=True, require_base_identity=True)

            # Удаление записей model.safetensors.index.json и tokenizer.json из манифеста (пока файлы лежат на диске) -> RuntimeError
            m_stripped_idx = copy.deepcopy(manifest)
            m_stripped_idx["base_model"]["identity_files"].pop("model.safetensors.index.json")
            m_stripped_idx["base_model"]["identity_files"].pop("tokenizer.json")
            with self.assertRaises(RuntimeError):
                verify_base_model_identity(m_stripped_idx, base_dir, strict=True, require_base_identity=True)

            # Перенаправление model.safetensors.index.json на неаттестованный unverified-alias.safetensors -> RuntimeError
            (base_dir / "unverified-alias.safetensors").write_bytes(b"TROJAN_SHARD")
            with self.assertRaises(RuntimeError):
                verify_base_model_identity(manifest, base_dir, strict=True, require_base_identity=True)
            (base_dir / "unverified-alias.safetensors").unlink()

            # Перенаправление weight_map внутри пересобранного индекса на отсутствующий в verified_safetensors шард -> RuntimeError
            (base_dir / "model.safetensors.index.json").write_text(
                '{"weight_map": {"model.norm.weight": "unverified-alias.safetensors"}}',
                encoding="utf-8",
            )
            m_bad_map = write_checkpoint_manifest(ckpt_dir, base_model_path=base_dir, extra={"weights_only": True})
            with self.assertRaises(RuntimeError):
                verify_base_model_identity(m_bad_map, base_dir, strict=True, require_base_identity=True)

    def test_validate_and_extract_calibration_strict_schema(self):
        valid = serve_app._validate_and_extract_calibration(
            {"T": {"choice": 1.0, "noul": 1.0, "score": 1.0}, "bias": {}},
            cal_sha="a" * 64,
            strict=True,
        )
        self.assertEqual(valid["T"], {"choice": 1.0, "noul": 1.0, "score": 1.0})
        self.assertEqual(valid["bias"], {})

        for bad_cal in (
            {},
            {"T": {}},
            {"T": {"choice": 1.0, "noul": 1.0}},  # missing score
            {"T": {"choice": 1.0, "noul": 1.0, "score": 1.0, "extra": 1.0}},
            {"T": {"choice": True, "noul": 1.0, "score": 1.0}},  # bool
            {"T": {"choice": float("inf"), "noul": 1.0, "score": 1.0}},  # inf
            {"T": {"choice": float("nan"), "noul": 1.0, "score": 1.0}},  # nan
            {"T": {"choice": 0.0, "noul": 1.0, "score": 1.0}},  # non-positive
            {"T": {"choice": 1.0, "noul": 1.0, "score": 1.0}, "bias": {"choice": 0.5}},  # non-zero bias in strict
            {"T": {"choice": 1.0, "noul": 1.0, "score": 1.0}, "bias": [0.0]},  # wrong bias type
        ):
            with self.assertRaises(RuntimeError, msg=f"Expected RuntimeError for {bad_cal!r}"):
                serve_app._validate_and_extract_calibration(bad_cal, cal_sha="a" * 64, strict=True)


if __name__ == "__main__":
    unittest.main()

