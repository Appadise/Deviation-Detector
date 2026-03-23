# Deviation Detector

A practical, deployable **run-based anomaly and fraud deviation detector** for logistics, e-commerce, supply chain, operations, and other event-driven workflows.

This project provides a **working open-source accelerator** that companies can deploy quickly and then extend according to their needs.

The goal is **not** to provide a toy demo.
The goal is to provide a **serious, production-oriented 95% solution** that already delivers strong value and can be further tailored for a perfect domain fit.

---

## Who This Is For

This system is designed for:

- Logistics service providers (3PL / LSP)
- E-commerce operations teams
- Warehouse and fulfillment managers
- Finance and procurement control teams
- Supply chain analysts
- Fraud and operations risk teams
- IT teams supporting workflow, ERP, OMS, WMS, AP, or case-management systems

You do **not** need a dedicated data science team to start using it.

If your organization can export **operational event histories into CSV files**, you can already train and score a detector.

---

## What The System Does

Deviation Detector learns **expected process behavior** from historical event flows and then flags **meaningful deviations** at both row/event level and case/journey level.

Typical use cases include:

- invoice and procurement anomaly detection
- logistics movement deviation detection
- order and parcel workflow anomalies
- warehouse exception discovery
- supply-chain process deviations
- event-flow fraud screening
- generic operational outlier detection in case-based processes

The system includes:

- A **run-based web interface** for creating and managing detectors
- **Training on historical event data**
- **Dataset scoring** for new files
- **Real-time single-event scoring** via API/UI
- **Training outlier review** so analysts can inspect unusual rows immediately after training
- **Analyst feedback labeling** to refine future model runs
- **Adaptive schema understanding** so the product uses the dimensions that are actually present in the uploaded data
- **Dynamic previews and suspicious-case queues**
- **Full source code** so organizations can extend it

---

## What Problems This Helps Solve

Deviation Detector helps teams:

- identify suspicious journeys earlier
- reduce manual review effort
- prioritize analyst queues
- catch process drift and operational exceptions
- investigate rare sequence patterns
- separate normal operational noise from genuinely suspicious behavior

Which ultimately supports:

- lower operational loss
- faster exception handling
- better auditability
- improved process control
- stronger fraud and deviation governance

---

## Typical Workflow

Most teams will use the system like this:

1. Create a new detector run in the UI
2. Name the run for the business process or domain
3. Upload a historical training CSV
4. Train the detector
5. Review the automatic training outlier list
6. Add analyst labels where useful
7. Upload periodic scoring files
8. Review suspicious cases and suspicious events
9. Download scored outputs
10. Re-train later using improved labeled history

This means the product works both as:

- a practical open-source detector for immediate use
- a strong base for client-specific extension and consulting work

---

## System Architecture

The system consists of three main components.

### Frontend

Technology: **TypeScript + browser UI served with the application**

Functions:

- create and delete detector runs
- upload training data
- upload scoring data
- review suspicious cases
- inspect training outliers
- apply analyst feedback labels
- preview results
- download scored outputs

### Backend API

Technology: **FastAPI + SQLite + file-backed run storage**

Functions:

- manage run lifecycle
- persist model artifacts per run
- validate uploads
- train models
- score datasets
- score individual records in real time
- store analyst feedback
- expose previews, status, metadata, and downloads

### Detection Pipeline

Technology: **Python + scikit-learn**

Functions:

- canonicalize uploaded schemas
- detect usable dimensions automatically
- build sequence-aware features
- train normal-behavior baselines
- optionally train supervised layers when labels exist
- score rows and aggregate suspicious cases
- generate model diagnostics and outlier review items

---

## Detection Modes

The system supports two practical operating patterns.

### Normal-Baseline Mode

The system learns expected normal behavior from historical event flows and then detects deviations statistically.

Best when:

- you have no fraud labels yet
- you want to start with unsupervised anomaly detection
- you want a stable operational baseline quickly

### Hybrid Mode

If labels exist and are usable, the system combines:

- a normal-behavior anomaly model
- rule-based risk signals
- a supervised classifier trained on labeled cases

Advantages:

- stronger ranking quality
- better precision and recall when labels are trustworthy
- safer operation because the normal baseline still contributes to scoring

This is the recommended mode whenever high-quality labels exist.

---

## What The Model Learns

The reference system learns from:

- event order within a case
- previous and next event transitions
- case-level sequence patterns
- event timing and delay behavior
- event-position irregularities
- activity repetition and case complexity
- optional numeric signals such as quantity, weight, value, and scan confidence
- optional actor or operator behavior
- optional route, carrier, location, and warehouse patterns when those dimensions exist

The product is intentionally **data-adaptive**:
if a dataset does not contain route, carrier, or location, the UI and outputs do not pretend those dimensions exist.

---

## Input Data Requirements

The product is designed to work with real-world operational exports.

### Minimum practical requirement

At minimum, the system should be able to identify:

- a timestamp column
- an event/activity column
- a stable case or entity identifier, either directly or via a mappable field

Useful identifiers include:

- case_id
- entity_id
- order_id
- parcel_id
- product_id

### Optional dimensions

When available, the system can also use:

- entity_type
- sku
- operator_id
- location
- carrier
- route_code
- warehouse_id
- quantity / expected_quantity
- weight / expected_weight
- order_value
- scan_confidence
- label

### Labels

If labels are present, the system can detect and use them automatically.

Typical supported labels include values such as:

- normal
- fraud
- anomaly
- suspicious
- yes / no
- 1 / 0

---

## Main Outputs

The system produces:

- suspicious event previews
- suspicious case queues
- optional suspicious-route summaries when route-like dimensions exist
- training outlier review items
- model diagnostics and metadata
- downloadable scored CSV outputs
- stored analyst feedback labels per run

---

## Running The System

The easiest way to run the system is with Docker.

### Requirements

Install:

- Docker
- Docker Compose

### Start The System

From the project root directory run:

```bash
docker compose up --build
```

### Open The Interface

Open your browser at the configured local service address, for example:

```text
http://localhost:8500
```

---

## Operational Notes

This repository is intended to be useful immediately, but it is also intentionally extensible.

Typical next-step extensions include:

- direct ERP / OMS / WMS integrations
- authentication and role management
- customer-specific label taxonomies
- workflow-specific feature engineering
- alert routing into case-management systems
- automated retraining jobs
- MLOps, monitoring, and governance layers
- custom dashboards and reporting
- domain-specific explainability

---

## Open Source Positioning

Deviation Detector is best understood as:

- a strong open-source accelerator
- a production-oriented reference implementation
- a usable near-production solution for many teams
- a base that can be customized into a perfect enterprise-specific deployment

Organizations can already create real value with the open-source version.

Teams that need a perfect, domain-specific deployment can extend it internally or engage professional support for customization.

---

## Author / Attribution

Developed and provided by:

**Marc Schmitt**

- Email: marc@appadise.com
- LinkedIn: linkedin.com/in/schmittmarc

---

## Final Note

This repository is intended as a **serious practical starting point for anomaly and deviation detection in operational event flows**.

Companies are encouraged to:

- use it
- extend it
- adapt it to their operations
- harden it for enterprise deployment where needed
