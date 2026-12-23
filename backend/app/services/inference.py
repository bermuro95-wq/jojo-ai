"""
JOJO AI inference service.

Loads JOJO's own trained Transformer checkpoint and matching tokenizer.
No external generative language model is used.
"""

from pathlib import Path
import queue
import sys
import threading
from threading import Lock

import torch

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
AI_DIR = PROJECT_ROOT / "ai"

if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from architecture.model import JojoConfig, JojoLMHeadModel
from tokenizer.jojo_tokenizer import JojoTokenizer
from app.core.config import settings


class InferenceUnavailableError(RuntimeError):
    """Raised when a usable JOJO checkpoint is unavailable."""


class JojoInference:

    _STREAM_END = object()

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.checkpoint_path = None
        self.tokenizer_path = None
        self.lock = Lock()

    @staticmethod
    def _resolve_path(configured_path: str) -> Path:
        path = Path(configured_path).expanduser()

        if path.is_absolute():
            return path.resolve()

        candidates = [
            (BACKEND_DIR / path).resolve(),
            (PROJECT_ROOT / path).resolve(),
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

        return candidates[0]

    def load(self):
        """Load the checkpoint and matching tokenizer once."""

        if self.model is not None and self.tokenizer is not None:
            return

        with self.lock:
            if self.model is not None and self.tokenizer is not None:
                return

            checkpoint_path = self._resolve_path(
                settings.JOJO_CHECKPOINT_PATH
            )
            tokenizer_path = self._resolve_path(
                settings.JOJO_TOKENIZER_PATH
            )

            if not checkpoint_path.is_file():
                raise InferenceUnavailableError(
                    "JOJO checkpoint is not available. "
                    "Train JOJO Mini and configure JOJO_CHECKPOINT_PATH."
                )

            if not (tokenizer_path / "tokenizer.json").is_file():
                raise InferenceUnavailableError(
                    "JOJO tokenizer files are missing. "
                    "Configure JOJO_TOKENIZER_PATH correctly."
                )

            try:
                checkpoint = torch.load(
                    checkpoint_path,
                    map_location=self.device,
                    weights_only=True,
                )

                if not isinstance(checkpoint, dict):
                    raise ValueError("Invalid checkpoint structure.")

                model_state = checkpoint.get("model")
                model_config = checkpoint.get("config")

                if not isinstance(model_state, dict):
                    raise ValueError("Checkpoint has no model weights.")

                if not isinstance(model_config, dict):
                    raise ValueError("Checkpoint has no model configuration.")

                config = JojoConfig(**model_config)

                tokenizer = JojoTokenizer.from_pretrained(
                    tokenizer_path
                )

                if tokenizer.vocab_size != config.vocab_size:
                    raise ValueError("Tokenizer vocabulary mismatch.")

                if tokenizer.pad_token_id != config.pad_token_id:
                    raise ValueError("Tokenizer PAD ID mismatch.")

                if tokenizer.bos_token_id != config.bos_token_id:
                    raise ValueError("Tokenizer BOS ID mismatch.")

                if tokenizer.eos_token_id != config.eos_token_id:
                    raise ValueError("Tokenizer EOS ID mismatch.")

                model = JojoLMHeadModel(config)
                model.load_state_dict(model_state, strict=True)
                model.to(self.device)
                model.eval()

                self.model = model
                self.tokenizer = tokenizer
                self.checkpoint_path = checkpoint_path
                self.tokenizer_path = tokenizer_path

            except Exception as exc:
                raise InferenceUnavailableError(
                    "JOJO checkpoint or tokenizer could not be loaded. "
                    "Verify that both belong to the same training run."
                ) from exc

    def _prepare_generation(
        self,
        prompt: str,
        max_new_tokens: int | None,
        temperature: float | None,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        self.load()

        max_new_tokens = (
            settings.JOJO_MAX_NEW_TOKENS
            if max_new_tokens is None
            else max_new_tokens
        )

        temperature = (
            settings.JOJO_TEMPERATURE
            if temperature is None
            else temperature
        )

        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
        ):
            raise ValueError("max_new_tokens must be an integer.")

        if not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be between 1 and 512.")

        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
        ):
            raise ValueError("temperature must be numeric.")

        if not 0.1 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.1 and 2.0.")

        context_size = self.model.config.n_positions
        prompt_budget = context_size - 1

        if prompt_budget < 1:
            raise ValueError("Model context window is too small.")

        encoded = self.tokenizer.encode(
            prompt,
            add_special_tokens=False,
            truncation=False,
        )

        token_ids = encoded["input_ids"][0]

        if not token_ids:
            raise ValueError("Prompt produced no tokens.")

        token_ids = token_ids[-prompt_budget:]

        input_ids = torch.tensor(
            [[self.tokenizer.bos_token_id] + token_ids],
            dtype=torch.long,
            device=self.device,
        )

        return input_ids, max_new_tokens, float(temperature)

    @staticmethod
    def _filter_logits(
        logits: torch.Tensor,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """Apply top-k and nucleus sampling filters."""

        logits = logits.clone()

        if top_k > 0:
            k = min(top_k, logits.size(-1))
            threshold = torch.topk(logits, k)[0][..., -1, None]
            logits = logits.masked_fill(
                logits < threshold,
                float("-inf"),
            )

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                logits,
                descending=True,
                dim=-1,
            )

            cumulative_probs = torch.softmax(
                sorted_logits,
                dim=-1,
            ).cumsum(dim=-1)

            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = (
                sorted_indices_to_remove[..., :-1].clone()
            )
            sorted_indices_to_remove[..., 0] = False

            indices_to_remove = torch.zeros_like(
                logits,
                dtype=torch.bool,
            ).scatter(
                -1,
                sorted_indices,
                sorted_indices_to_remove,
            )

            logits = logits.masked_fill(
                indices_to_remove,
                float("-inf"),
            )

        return logits

    def _next_token(
        self,
        current_input: torch.Tensor,
        past_key_values,
        temperature: float,
    ):
        outputs = self.model(
            input_ids=current_input,
            past_key_values=past_key_values,
            use_cache=True,
        )

        logits = outputs["logits"][:, -1, :] / temperature
        new_cache = outputs["past_key_values"]

        logits = self._filter_logits(
            logits,
            top_k=50,
            top_p=0.9,
        )

        probabilities = torch.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1,
        )

        return next_token, new_cache

    def _generate_stream_worker(
        self,
        prompt: str,
        max_new_tokens: int | None,
        temperature: float | None,
        output_queue: queue.Queue,
    ):
        """Generate in one dedicated thread and publish text snapshots."""

        try:
            input_ids, max_new_tokens, temperature = (
                self._prepare_generation(
                    prompt,
                    max_new_tokens,
                    temperature,
                )
            )

            generated = input_ids
            generated_ids = []
            past_key_values = None

            with self.lock, torch.inference_mode():
                for _ in range(max_new_tokens):
                    cache_length = (
                        past_key_values[0][0].size(-2)
                        if past_key_values is not None
                        else 0
                    )

                    if (
                        past_key_values is None
                        or cache_length >= self.model.config.n_positions
                    ):
                        current_input = generated[
                            :, -self.model.config.n_positions:
                        ]
                        past_key_values = None
                    else:
                        current_input = generated[:, -1:]

                    next_token, past_key_values = self._next_token(
                        current_input,
                        past_key_values,
                        temperature,
                    )

                    token_id = next_token.item()

                    if token_id == self.tokenizer.eos_token_id:
                        break

                    generated = torch.cat(
                        [generated, next_token],
                        dim=1,
                    )
                    generated_ids.append(token_id)

                    text_snapshot = self.tokenizer.decode(
                        generated_ids,
                        skip_special_tokens=True,
                    )

                    output_queue.put({
                        "type": "text",
                        "text": text_snapshot,
                    })

            final_text = self.tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()

            output_queue.put({
                "type": "done",
                "generated": final_text,
                "model": "jojo-mini",
                "device": str(self.device),
                "generated_tokens": len(generated_ids),
                "checkpoint": str(self.checkpoint_path),
            })

        except Exception as exc:
            output_queue.put({
                "type": "error",
                "error": str(exc),
            })

        finally:
            output_queue.put(self._STREAM_END)

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ):
        """Yield incremental text snapshots from a dedicated thread."""

        output_queue = queue.Queue()

        worker = threading.Thread(
            target=self._generate_stream_worker,
            args=(
                prompt,
                max_new_tokens,
                temperature,
                output_queue,
            ),
            daemon=True,
        )

        worker.start()

        while True:
            item = output_queue.get()

            if item is self._STREAM_END:
                break

            yield item

        worker.join()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict:
        """Generate a complete response using the KV cache."""

        input_ids, max_new_tokens, temperature = (
            self._prepare_generation(
                prompt,
                max_new_tokens,
                temperature,
            )
        )

        generated = input_ids
        generated_ids = []
        past_key_values = None

        with self.lock, torch.inference_mode():
            for _ in range(max_new_tokens):
                cache_length = (
                    past_key_values[0][0].size(-2)
                    if past_key_values is not None
                    else 0
                )

                if (
                    past_key_values is None
                    or cache_length >= self.model.config.n_positions
                ):
                    current_input = generated[
                        :, -self.model.config.n_positions:
                    ]
                    past_key_values = None
                else:
                    current_input = generated[:, -1:]

                next_token, past_key_values = self._next_token(
                    current_input,
                    past_key_values,
                    temperature,
                )

                token_id = next_token.item()

                if token_id == self.tokenizer.eos_token_id:
                    break

                generated = torch.cat(
                    [generated, next_token],
                    dim=1,
                )
                generated_ids.append(token_id)

        generated_text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        return {
            "generated": generated_text,
            "model": "jojo-mini",
            "device": str(self.device),
            "generated_tokens": len(generated_ids),
            "checkpoint": str(self.checkpoint_path),
        }


_generator = JojoInference()


def get_generator() -> JojoInference:
    """Return the shared JOJO inference service."""
    return _generator