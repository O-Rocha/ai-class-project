import torch
from torch import nn


class TransformerEncoderBlock(nn.Module):
    """Bloco encoder com atenção multi-cabeça, resíduos, normalização e rede feed-forward."""

    def __init__(self, d_model, num_heads, feedforward_dim, dropout=0.1):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(d_model)

        self.feedforward = nn.Sequential(
            nn.Linear(d_model, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, d_model),
        )
        self.feedforward_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(d_model)

    def forward(self, tokens, return_attention=True):
        attention_output, attention_weights = self.self_attention(
            tokens,
            tokens,
            tokens,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        tokens = self.attention_norm(tokens + self.attention_dropout(attention_output))
        feedforward_output = self.feedforward(tokens)
        tokens = self.feedforward_norm(tokens + self.feedforward_dropout(feedforward_output))
        return tokens, attention_weights


class TimeSeriesTransformer(nn.Module):
    """Encoder Transformer para previsão do próximo token e das próximas 24 horas."""

    def __init__(
        self,
        input_features=14,
        context_tokens=24,
        d_model=64,
        num_heads=4,
        num_encoder_layers=2,
        feedforward_dim=128,
        forecast_tokens=24,
        dropout=0.1,
    ):
        super().__init__()

        self.input_features = input_features
        self.context_tokens = context_tokens
        self.forecast_tokens = forecast_tokens
        self.input_projection = nn.Linear(input_features, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, context_tokens, d_model))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, feedforward_dim, dropout)
            for _ in range(num_encoder_layers)
        ])
        self.next_token_head = nn.Linear(d_model, input_features)
        self.forecast_tokens = forecast_tokens

    def forward(self, inputs, return_attention=True, forecast_steps=None):
        """Prevê tokens futuros autoregressivamente e retorna pesos de atenção.

        Args:
            inputs: Tensor float com formato [batch, tokens, variáveis].
            return_attention: Se verdadeiro, inclui os pesos das cabeças de atenção.
            forecast_steps: Quantidade de tokens futuros a prever. Por padrão,
                usa `forecast_tokens` configurado no modelo.

        Returns:
            Dicionário com `next_token` [batch, 1, variáveis],
            `forecast` [batch, passos, variáveis] e `attention` do primeiro
            passo (lista de tensores [batch, cabeças, tokens, tokens]).
        """
        if forecast_steps is None:
            forecast_steps = self.forecast_tokens
        if forecast_steps < 1:
            raise ValueError("A quantidade de passos futuros deve ser positiva.")

        rolling_context = inputs
        attention_weights = []
        predictions = []

        for step in range(forecast_steps):
            encoded = self.input_projection(rolling_context) + self.position_embedding

            step_attention = []
            for layer in self.encoder_layers:
                encoded, weights = layer(encoded, return_attention=return_attention)
                if return_attention:
                    step_attention.append(weights)

            if step == 0:
                attention_weights = step_attention

            context_summary = encoded[:, -1, :]
            next_prediction = self.next_token_head(context_summary).unsqueeze(1)
            predictions.append(next_prediction)
            rolling_context = torch.cat((rolling_context[:, 1:, :], next_prediction), dim=1)

        forecast = torch.cat(predictions, dim=1)

        return {
            "next_token": forecast[:, :1, :],
            "forecast": forecast,
            "attention": attention_weights,
        }
