# Integrations and API

## QuickBooks Online
Admins connect QuickBooks Online from Settings > Integrations. Paid invoices sync to QuickBooks every hour. Customers are matched by email address.

## Google Calendar
Dispatchers can sync the Schedule board to Google Calendar. Changes in BoxRoute appear in Google Calendar within 5 minutes, but changes made in Google Calendar do not sync back.

## Public REST API
Admins create API keys in Settings > Developers. The API allows 100 requests per minute per key. Requests over the limit receive HTTP 429 and should be retried after the time in the Retry-After header.
