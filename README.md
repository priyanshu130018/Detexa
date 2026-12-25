# Detexa

**Detexa helps fraud analysts spot suspicious payments as they happen and understand why a payment was flagged.** It scores each transaction, applies fraud rules and shows the decision on a live dashboard.

Imagine a customer makes five payments in a minute from a device that several other accounts have used. Detexa checks the recent activity and looks for links between accounts. An analyst can open the alert, inspect the payments and see which details influenced the fraud score.

## What you can do

- **Monitor payments.** Watch incoming transactions and filter them by risk level, decision or fraud status.
- **Investigate an alert.** Review the payment history, explore shared devices and IP addresses, and see how each factor affected the score.
- **Record a decision.** Analysts can review alerts and administrators can mark them as confirmed fraud or false alarms.
- **Try a sample payment.** Submit a transaction through the API and inspect its score, decision and explanation.

## End-to-End Data Flow

After Detexa saves a payment decision in Neon PostgreSQL, it updates the dashboard and calculates the reasons behind the score in parallel.

```mermaid
flowchart TD
    API["FastAPI checks the payment"] --> Queue["Kafka queues the event"]
    Queue --> Worker["Worker checks Redis history"]
    Worker --> Model["XGBoost scores fraud risk"]
    Model --> Rules{"Risk decision"}

    Rules --> Allow["Allow payment"]
    Rules --> Review["Send for review"]
    Rules --> Block["Block payment"]

    Allow --> DB[("Save decision in Neon")]
    Review --> DB
    Block --> DB

    DB --> Publish["Kafka sends results and alerts"]
    Publish --> Live["Redis notifies the API"]
    Live --> Display["React shows the decision"]

    DB --> Explain["SHAP explains the score"]
    Explain --> Details["Analyst sees risk factors"]
```

The [prediction API](docs/API.md) also supports `CHALLENGE`, which asks the customer to verify their identity. [Read about payment processing and retries](docs/reference/stream-pipeline.md).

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
