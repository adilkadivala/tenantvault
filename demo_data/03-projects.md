# Active Projects (2025–2026)

## Project Kestrel

Project Kestrel is the migration of Riverbed, the telemetry pipeline, from a self-managed Kafka
cluster to a managed streaming service. Kestrel is run by the Data Platform team. The goal is to
cut telemetry ingestion latency from 90 seconds to under 10 seconds so that Tidewater Scheduler can
react to battery state changes faster. Kestrel's target completion date is June 2026.
(Note: the project name is unrelated to the investor Kestrel Capital.)

## Project Halcyon

Project Halcyon adds probabilistic forecasts (P10/P50/P90 bands) to Lumen Forecast. Halcyon is run
by the Forecasting team. Customer research found that NordGrid Distribution's control-room operators
want uncertainty bands before trusting automated battery dispatch. Halcyon depends on Project
Kestrel because the probabilistic model needs fresher telemetry.

## Project Saltmarsh

Project Saltmarsh is a pilot of Tidewater Scheduler for hydrogen electrolysers instead of batteries.
Saltmarsh is run by the Optimisation team together with Baltic Wind Partners, the pilot customer.
The pilot started in January 2026 and has a budget of EUR 650,000, half of which is funded by an
EU innovation grant.

## Project Lantern

Project Lantern rebuilds Gridlens alerts so operators can acknowledge, snooze and escalate alerts
from mobile devices. Lantern is run by the Frontend team and is scheduled to ship in April 2026.

## Dependencies at a glance

Halcyon depends on Kestrel. Tidewater Scheduler depends on Lumen Forecast and on the Riverbed
telemetry pipeline. Gridlens depends on Tidewater Scheduler and Lumen Forecast for the data it shows.
