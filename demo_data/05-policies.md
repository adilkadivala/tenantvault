# Engineering Policies

## On-call policy

Every engineering team except Frontend takes part in the primary on-call rotation; Frontend
engineers join the secondary rotation only. On-call shifts are one week long and hand over on
Mondays at 10:00 CET. The on-call allowance is EUR 450 per week. An engineer may not be primary
on-call more than one week in four.

## Incident severity levels

- SEV-1: a customer cannot dispatch assets or a data breach is suspected. Page the CTO and the CEO.
- SEV-2: wrong or stale data reaches a customer, or financial impact above EUR 10,000. Page the
  owning team lead and notify the COO.
- SEV-3: degraded service with a working fallback. Handled by the on-call engineer during
  business hours.

## Data retention

Raw telemetry collected by Riverbed is kept for 25 months, then aggregated to hourly values and
kept for 7 years. Forecast outputs are kept for 36 months. Customer contract documents are kept
for 10 years after the contract ends.

## Change management

Changes to Tidewater Scheduler's optimisation model require review by two members of the
Optimisation team and a backtest on at least 90 days of historical data. Deployments to production
are frozen from 20 December to 3 January each year.

## Security

All production access goes through single sign-on with hardware security keys. Customer data is
encrypted at rest with per-customer keys. The security lead is Elif Demir, who reports to the CTO.
Penetration tests are run twice a year by an external firm.
