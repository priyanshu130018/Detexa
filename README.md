# Detexa

**Detexa helps fraud analysts spot suspicious payments as they happen and understand why a payment was flagged.** It scores each transaction, applies fraud rules and shows the decision on a live dashboard.

Imagine a customer makes five payments in a minute from a device that several other accounts have used. Detexa checks the recent activity and looks for links between accounts. An analyst can open the alert, inspect the payments and see which details influenced the fraud score.

## What you can do

- **Monitor payments.** Watch incoming transactions and filter them by risk level, decision or fraud status.
- **Investigate an alert.** Review the payment history, explore shared devices and IP addresses, and see how each factor affected the score.
- **Record a decision.** Analysts can review alerts and administrators can mark them as confirmed fraud or false alarms.
- **Try a sample payment.** Submit a transaction through the API and inspect its score, decision and explanation.

## End-to-End Data Flow

| Step | What happens to a payment |
| --- | --- |
| 1. Receive | The FastAPI backend checks the payment details and sends the event to Kafka. |
| 2. Check recent activity | The streaming worker reads the event. Redis helps it count recent payments and check for shared devices or IP addresses. |
| 3. Assess risk | The XGBoost model estimates fraud risk. Detexa combines the score with its rules to decide how to handle the payment. |
| 4. Save the result | Detexa stores the payment, score and decision in Neon PostgreSQL. A background worker calculates which details influenced the score. |
| 5. Update the dashboard | Redis sends updates to the API, which delivers them to the React dashboard over a WebSocket or an event stream. |

Detexa can **allow** a payment, **challenge** the customer to verify their identity, **send it for review**, or **block** it. [See how the streaming worker processes and retries payments](docs/reference/stream-pipeline.md).

## Run Detexa

Follow the [deployment guide](docs/DEPLOYMENT.md) to configure Neon and the application secret. Docker Compose starts the website, API, Redis, Kafka and background workers. Run these commands from the project root after configuring `.env`.

```sh
docker compose up -d --build --wait
docker compose ps
```

Open the [dashboard](http://127.0.0.1:5173/), check [service readiness](http://127.0.0.1:8000/health/ready), or explore the [interactive API](http://127.0.0.1:8000/docs). To see sample requests and responses without sending a payment, import the [Postman collection](postman/Detexa.postman_collection.json) and [local environment](postman/Detexa.postman_environment.json).

## Project guides

| Guide | What you'll find |
| --- | --- |
| [Architecture](docs/ARCHITECTURE.md) | How the services work together and how Detexa makes decisions |
| [Development](docs/DEVELOPMENT.md) | Local setup, database migrations and automated tests |
| [Deployment](docs/DEPLOYMENT.md) | Neon configuration, Docker startup and service health checks |
| [API](docs/API.md) | Authentication, payment scoring, fraud alerts and live events |
| [Security](docs/SECURITY.md) | Access controls and protection of payment data |

## Data and research

The transaction model was trained on IEEE-CIS payment data. Detexa converts dollar amounts to rupees using the fixed `USD_TO_INR_RATE` in [the transaction processing code](backend/app/features/shared_features.py). For example, a payment of 100 USD appears as ₹8,350. Payment mode, city and UPI address are synthetic details added for the Indian banking demo.

The [UPI research](research/upi/india_v2/comparison.md) compares fraud models on simulated payments. The optional [shadow service](backend/upi_shadow/SHADOW_SCORING.md) can score payments independently while Detexa continues making its usual decisions. See the [performance report](docs/reports/stream-performance.md) for details on how the worker handles payments under load.

## License

MIT
