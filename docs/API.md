# API reference

Base URL: `http://localhost:8000`. Interactive OpenAPI documentation: `/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Service health, active model and uptime |
| GET | /models | Local model benchmark profiles |
| GET | /system | Resource snapshot |
| GET | /telemetry | Runtime local and cloud statistics |
| GET | /cloud/status | Cloud configuration status |
| POST | /predict | Sentiment inference |

## Prediction request

```json
{
  "text": "This product is excellent.",
  "mode": "auto",
  "min_accuracy": 0.90,
  "allow_cloud": false,
  "allow_unverified_cloud": false
}
```

Text must be nonempty, with a maximum of 10,000 characters. Modes: auto, fast, accurate, efficient. Minimum benchmark accuracy ranges from 0 to 1 and applies to auto mode. Cloud permission defaults to false.

Responses include prediction, confidence (null for cloud), model_used, execution_target, provider, model_switched, model_load_ms, inference_ms, total_latency_ms and routing metadata. Cloud responses may also include token usage. Routing metadata explains selection and available benchmark estimates; unavailable cloud metrics may be null.

A routing failure can return HTTP 503, invalid input can return HTTP 400 or validation HTTP 422. A 95% minimum accuracy request exceeds the measured local profiles; in auto mode cloud fallback requires both permission flags and configured cloud credentials. This explicitly waives the unverified accuracy constraint rather than guaranteeing 95% accuracy.

The service is designed for local access, not public unauthenticated exposure.
