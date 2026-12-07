
from prefect import serve
from flows.telco_churn_flow import telco_churn_flow

if __name__ == "__main__":

    # Register the deployment with Prefect Cloud
    deployment = telco_churn_flow.to_deployment(
        name="group20-telco-churn-every-2-minutes",
        interval=120,
        paused=False,
        tags=["group20", "telco-churn"],
        concurrency_limit=1
    )

    # Run scheduled deployment executions locally on Mac
    serve(
        deployment,
        pause_on_shutdown=False,
        limit=1
    )
