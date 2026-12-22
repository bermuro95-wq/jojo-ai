
"""
JOJO AI inference service.

Loads JOJO's own trained Transformer checkpoint and matching tokenizer.
No external generative language model is used.
"""

from pathlib import Path
import sys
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

    def generate(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict:
        """Generate text while preserving the exact prompt formatting."""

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

        # Preserve leading newline and trailing space.
        # ConversationDataset uses both when constructing messages.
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

        with self.lock, torch.inference_mode():
            generated_ids = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=float(temperature),
                top_k=50,
                top_p=0.9,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_tokens = generated_ids[0].tolist()
        new_tokens = generated_tokens[input_ids.shape[1]:]

        generated_text = self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

        return {
            "generated": generated_text,
            "model": "jojo-mini",
            "device": str(self.device),
            "generated_tokens": len(new_tokens),
            "checkpoint": str(self.checkpoint_path),
        }


_generator = JojoInference()


def get_generator() -> JojoInference:
    """Return the shared JOJO inference service."""
    return _generator
