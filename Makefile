-include .env
export

.PHONY: help up down down-volumes logs logs-kafka logs-airflow ps \
        kafka-topics create-topic shell-postgres restart-airflow rollback

POSTGRES_USER ?= energy_user
POSTGRES_DB   ?= energy_db

help: ## Show available commands
	@echo ""
	@echo "Energy Price Predictor — available targets:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'
	@echo ""

up: ## Start all services detached
	docker compose up -d

down: ## Stop and remove containers (keep volumes)
	docker compose down

down-volumes: ## Stop and remove containers AND volumes (full reset)
	docker compose down -v

logs: ## Follow logs for all services
	docker compose logs -f

logs-kafka: ## Follow logs for kafka service only
	docker compose logs -f kafka

logs-airflow: ## Follow logs for airflow-webserver only
	docker compose logs -f airflow-webserver

ps: ## Show running containers
	docker compose ps

kafka-topics: ## List all Kafka topics
	docker compose exec kafka kafka-topics --bootstrap-server localhost:9092 --list

create-topic: ## Create energy-prices-raw (3 partitions) and DLQ topic (1 partition)
	docker compose exec kafka kafka-topics \
		--bootstrap-server localhost:9092 \
		--create \
		--if-not-exists \
		--topic energy-prices-raw \
		--partitions 3 \
		--replication-factor 1
	docker compose exec kafka kafka-topics \
		--bootstrap-server localhost:9092 \
		--create \
		--if-not-exists \
		--topic energy-prices-raw.dlq \
		--partitions 1 \
		--replication-factor 1

shell-postgres: ## Open a psql shell into postgres
	docker compose exec -it postgres psql -U $(POSTGRES_USER) -d $(POSTGRES_DB)

restart-airflow: ## Restart webserver and scheduler only
	docker compose restart airflow-webserver airflow-scheduler

rollback: ## Roll back the champion alias to the previous model version
	docker compose exec api python /scripts/rollback_model.py
