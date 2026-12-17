# Engineering Teams and People

This handbook page lists Helioscope's engineering teams, who leads them and what they own.

## Forecasting team

The Forecasting team is led by Dr. Sofia Marchetti. The Forecasting team owns the Lumen Forecast
product and the weather-ingest service, which pulls numerical weather predictions from three
providers every hour. Sofia Marchetti joined Helioscope in 2020 from the Royal Netherlands
Meteorological Institute.

## Optimisation team

The Optimisation team is led by Kenji Watanabe. The Optimisation team built the Tidewater Scheduler
and still owns it. Kenji Watanabe previously worked on unit-commitment solvers at a utility.
The team uses a mixed-integer linear programming solver and re-plans battery schedules every
15 minutes.

## Data Platform team

The Data Platform team is led by Rui Carvalho and is based in the Lisbon office. The Data Platform
team owns the telemetry pipeline (called "Riverbed") that collects meter and battery readings from
customer sites, and the feature store that both Lumen Forecast and Tidewater Scheduler read from.

## Frontend team

The Frontend team is led by Hannah Okoro. The Frontend team built Gridlens, the operator dashboard,
and owns the public API gateway.

## Site Reliability team

The Site Reliability Engineering (SRE) team is led by Mateo Alvarez. SRE runs the on-call rotation,
the Kubernetes clusters and the incident process. Every incident has an SRE incident commander.

## Reporting lines

All five team leads report to the CTO, Tomasz Wilk, with one exception: Mateo Alvarez (SRE) reports
to the COO, Amara Nwosu, because SRE also supports the Field Operations group. Rui Carvalho is
the designated deputy CTO when Tomasz Wilk is on leave.
