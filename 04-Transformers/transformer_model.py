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

    def forward(self, tokens):
        attention_output, attention_weights = self.self_attention(
            tokens,
            tokens,
            tokens,
            need_weights=True,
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
        self.forecast_head = nn.Linear(d_model, forecast_tokens * input_features)

    def forward(self, inputs):
        """Retorna previsões e os pesos de atenção de cada bloco.

        Args:
            inputs: Tensor float com formato [batch, tokens, variáveis].

        Returns:
            Dicionário com `next_token` [batch, 1, variáveis],
            `forecast` [batch, forecast_tokens, variáveis] e `attention`
            (lista de tensores [batch, cabeças, tokens, tokens]).
        """
        
        encoded = self.input_projection(inputs) + self.position_embedding
        attention_weights = []

        for layer in self.encoder_layers:
            encoded, weights = layer(encoded)
            attention_weights.append(weights)

        context_summary = encoded[:, -1, :]
        next_token = self.next_token_head(context_summary).unsqueeze(1)
        forecast = self.forecast_head(context_summary).view(
            inputs.shape[0],
            self.forecast_tokens,
            self.input_features,
        )

        return {
            "next_token": next_token,
            "forecast": forecast,
            "attention": attention_weights,
        }
