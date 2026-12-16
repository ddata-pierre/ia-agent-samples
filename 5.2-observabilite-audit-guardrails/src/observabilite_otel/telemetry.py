"""Initialisation du SDK OpenTelemetry et helpers de traçage GenAI / MCP."""

from contextlib import contextmanager
from typing import Dict, Any, Optional
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, DEPLOYMENT_ENVIRONMENT
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.trace import Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from loguru import logger

from .config import settings


_propagator = TraceContextTextMapPropagator()


def init_telemetry(service_name: str, custom_exporter: Optional[SpanExporter] = None) -> trace.Tracer:
    """Configure le TracerProvider global pour un microservice (Orchestrateur ou Serveur MCP)."""
    resource = Resource.create({
        SERVICE_NAME: service_name,
        DEPLOYMENT_ENVIRONMENT: settings.environment,
    })

    provider = TracerProvider(resource=resource)

    if custom_exporter is not None:
        exporter = custom_exporter
    elif settings.otel_enabled:
        exporter = OTLPSpanExporter(endpoint=settings.otlp_endpoint)
    else:
        exporter = None

    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    logger.info(f"[OTEL] Télémétrie initialisée pour '{service_name}' (endpoint={settings.otlp_endpoint})")
    return trace.get_tracer(service_name)


def injecter_contexte_http(headers: Dict[str, str]) -> Dict[str, str]:
    """Injecte l'en-tête W3C `traceparent` dans une requête sortante (ex: appel serveur MCP)."""
    _propagator.inject(headers)
    return headers


def extraire_contexte_http(headers: Dict[str, str]):
    """Extrait le contexte de trace parent depuis les en-têtes HTTP entrants."""
    # Normalisation des clés en minuscules pour compatibilité ASGI/Starlette/FastAPI
    normalized = {k.lower(): v for k, v in headers.items()}
    return _propagator.extract(carrier=normalized)


@contextmanager
def span_genai(
    tracer: trace.Tracer,
    span_name: str,
    system: str,
    model: str,
    prompt: Optional[str] = None,
):
    """Gestionnaire de contexte normalisant les attributs OTel GenAI sur un appel LLM."""
    with tracer.start_as_current_span(span_name) as span:
        span.set_attribute("gen_ai.system", system)
        span.set_attribute("gen_ai.request.model", model)
        if prompt and settings.capture_prompts:
            span.set_attribute("gen_ai.prompt", prompt[:1000])  # Tronqué par sécurité

        metrics_holder: Dict[str, Any] = {}
        try:
            yield span, metrics_holder
            if "input_tokens" in metrics_holder:
                span.set_attribute("gen_ai.usage.input_tokens", metrics_holder["input_tokens"])
            if "output_tokens" in metrics_holder:
                span.set_attribute("gen_ai.usage.output_tokens", metrics_holder["output_tokens"])
            if "completion" in metrics_holder and settings.capture_prompts:
                span.set_attribute("gen_ai.completion", str(metrics_holder["completion"])[:1000])
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


