from __future__ import annotations
import typing as t
import os
import re
import time
import base64
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from contextlib import suppress
import json
import asyncio
import traceback
import requests
import logging
from fastapi import HTTPException
from kubernetes import client, config, watch
from kubernetes.client import CustomObjectsApi, V1ContainerStatus, V1Job, V1JobCondition, V1JobStatus, V1ObjectMeta, V1Pod, V1PodSpec, V1PodStatus
from kubernetes.client.rest import ApiException

if t.TYPE_CHECKING:
    from urllib3 import HTTPResponse

from core.config.root import Config
from core.config.job import JobMode
from utils import yaml
from utils.helpers import get_system_timezone
from api.config import settings
from api.enums import JobStatus
from api.schemas import JobStatusResponse, JobInfoResponse, JobMetricsResponse, DataFetchResponse
from api.integrations.base_adapter import JobManagerAdapter
from api.integrations.parser import PySparkLogParser
from api.integrations.victorialogs.client import VictoriaLogsClient
from api.tools.preview_worker import DATA_START_DELIMITER, DATA_END_DELIMITER


logger = logging.getLogger(__name__)
_kubernetes_adapter_instance: "KubernetesAdapter" = None

K8S_IMAGE_PULL_ERROR_REASONS: t.FrozenSet[str] = frozenset({"ImagePullBackOff", "ErrImagePull"})
K8S_FATAL_WAITING_REASONS: t.FrozenSet[str] = K8S_IMAGE_PULL_ERROR_REASONS | frozenset(
    {"InvalidImageName", "CreateContainerConfigError"}
)
_CONFIG_ERROR_GRACE_SECONDS: float = 10.0

class KubernetesAdapter(JobManagerAdapter):
    """
    Manages ETL jobs as Kubernetes Jobs.
    
    This adapter uses a hybrid strategy:
    - BATCH jobs are configured with no retries (fail-fast).
    - STREAMING jobs are configured with a limited number of retries to handle transient errors.
    """
    _SEPARATOR = '-'
    _REDACT_REGEX = re.compile(
        r"(?i)secrets?|pass(word|wd|phrase)?|pwd|tokens?|"
        r"access[._-]?key|api[._-]?key|private[._-]?key|auth[._-]?key|"
        r"creds?|credentials?"
    )

    def __init__(self, kubeconfig_path: t.Optional[str] = None, namespace: t.Optional[str] = None):
        try:
            config.load_incluster_config()
            logger.info("Successfully loaded in-cluster Kubernetes configuration.")
        except config.ConfigException:
            logger.info("Not in a cluster. Attempting to load configuration from kubeconfig file(s).")
            try:
                final_kubeconfig_path = kubeconfig_path or settings.KUBECONFIG
                config.load_kube_config(config_file=final_kubeconfig_path)
                logger.info(f"Loaded Kubernetes configuration from kubeconfig path: {final_kubeconfig_path}")
            except (config.ConfigException, FileNotFoundError) as e:
                logger.error(f"Could not configure Kubernetes client from any source. "
                             f"Please ensure you are either running inside a Kubernetes cluster or your "
                             f"kubeconfig file is correctly configured at the path specified by KUBECONFIG. Error: {e}")
                raise e

        self.namespace = namespace or settings.KUBE_NAMESPACE
        self.core_v1_api = client.CoreV1Api()
        self.batch_v1_api = client.BatchV1Api()
        self.custom_objects_api = CustomObjectsApi()

        self.logs_provider = settings.LOGS_PROVIDER.lower()
        if self.logs_provider == "victorialogs":
            self.vlogs_client = VictoriaLogsClient()
        else:
            self.vlogs_client = None

        try:
            self.core_v1_api.read_namespace(name=self.namespace)
            logger.info(f"Namespace '{self.namespace}' already exists.")
        except ApiException as e:
            if e.status == 404:
                logger.warning(f"Namespace '{self.namespace}' not found. Attempting to create it.")
                namespace_body = client.V1Namespace(metadata=client.V1ObjectMeta(name=self.namespace))
                try:
                    self.core_v1_api.create_namespace(body=namespace_body)
                    logger.info(f"Successfully created namespace '{self.namespace}'.")
                except ApiException as create_e:
                    if create_e.status == 409:
                        logger.info(f"Namespace '{self.namespace}' was created concurrently.")
                    else:
                        logger.error(f"Failed to create namespace '{self.namespace}'. Error: {create_e.reason}")
                        raise create_e # Re-raise if creation fails
            elif e.status == 403:
                logger.warning(
                    f"Skipping namespace verification for '{self.namespace}' due to 403 Forbidden (namespace-scoped RBAC). "
                    "Assuming namespace already exists."
                )
            else:
                logger.error(f"Failed to read namespace '{self.namespace}'. Error: {e.reason}")
                raise e # Re-raise for other errors (e.g., permissions)

        logger.info(f"Kubernetes adapter initialized for namespace '{self.namespace}'.")

        self.host_timezone = get_system_timezone()
        super().__init__()
        logger.info(f"Configured timezone for Kubernetes pods as '{self.host_timezone}'.")

    def _perform_submit(self, config: Config, id: str, name: t.Optional[str] = None, checkpoint_dir: t.Optional[str]=None) -> JobStatusResponse:
        id_in_k8s_name = self._normalize_k8s_name(id)
        name_in_k8s_name = self._normalize_k8s_name(name)
        resource_name = f"{name_in_k8s_name}{self._SEPARATOR}{id_in_k8s_name}"
        resource_name_norm = self._normalize_k8s_name(resource_name)
        if len(resource_name_norm) < len(resource_name):
            name_in_k8s_name = name_in_k8s_name[:len(resource_name_norm)-len(resource_name)]
            resource_name = self._normalize_k8s_name(f"{name_in_k8s_name}{self._SEPARATOR}{id_in_k8s_name}")

        id_in_label = self._normalize_label_value(id)
        name_in_label = self._normalize_label_value(name)
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        job_mode = config.job_properties.get("job_mode", JobMode.BATCH)
        labels = {
            "app.kubernetes.io/managed-by": app_name_label,
            f"{app_name_label}/job-id": id_in_label,
            f"{app_name_label}/job-name": name_in_label,
            f"{app_name_label}/job-mode": str(job_mode).lower()
        }

        if job_mode == JobMode.STREAMING:
            checkpoint_dir = checkpoint_dir or settings.CHECKPOINT_DIR
        if checkpoint_dir:
            pvc_name = settings.KUBE_CHECKPOINT_PVC_NAME
            if not self._check_pvc_exists(pvc_name):
                # Fail fast with a clear error message
                error_detail = (
                    f"Required PersistentVolumeClaim '{pvc_name}' not found in namespace '{self.namespace}'."
                )
                logger.error(f"Job '{id}' submission failed: {error_detail}")
                raise HTTPException(status_code=404, detail=error_detail)

        if config.get_executor() and config.get_executor().type_ == "spark":
            if settings.SPARK_EVENT_LOG_ENABLED:
                log_pvc_name = settings.KUBE_LOG_PVC_NAME
                if not self._check_pvc_exists(log_pvc_name):
                    error_detail = f"Required PersistentVolumeClaim '{log_pvc_name}' for Spark event logs not found in namespace '{self.namespace}'."
                    logger.error(f"Job '{id}' submission failed: {error_detail}")
                    raise HTTPException(status_code=404, detail=error_detail)

        existing_job = self._get_job_by_id(id)
        if existing_job:
            status = self._get_status_from_k8s_job(existing_job)
            if status == JobStatus.PENDING and existing_job.metadata and existing_job.metadata.name:
                if self._get_pod_waiting_error(existing_job.metadata.name) is not None:
                    status = JobStatus.FAILED
            if not status.is_end_state():
                logger.warning(f"A job with ID '{id}' is already active. Skipping submission.")
                return JobStatusResponse(job_id=id, job_name=name, status=status, message=f"Job is already active with status: {status.value}.")

            logger.info(f"Found a non-active job for ID '{id}'. Deleting old resources before resubmission.")
            deleted = self._delete_k8s_job_by_name(
                existing_job.metadata.name,
                uid=existing_job.metadata.uid,
                wait_for_deletion=True,
            )
            if not deleted:
                logger.info(f"Concurrent submission detected while replacing job '{id}'. Treating as success.")
                return JobStatusResponse(job_id=id, job_name=name, status=JobStatus.PENDING, message=f"Job already submitted to Kubernetes as '{resource_name}'.")

        # Clean up orphaned Secrets/ConfigMaps only when not owned by a live Job.
        if not self._cleanup_orphaned_config_resources(resource_name):
            logger.info(f"Concurrent submission detected: Secret '{resource_name}' is owned by an active Job. Treating as success.")
            return JobStatusResponse(job_id=id, job_name=name, status=JobStatus.PENDING, message=f"Job already submitted to Kubernetes as '{resource_name}'.")

        created_job: t.Optional[V1Job] = None
        try:
            job_object = self._create_k8s_job_object(resource_name, labels, config, checkpoint_dir)
            created_job = self.batch_v1_api.create_namespaced_job(namespace=self.namespace, body=job_object)
            self._create_job_configurations(resource_name, labels, config, owner=created_job)
            logger.info(f"Successfully submitted Kubernetes Job '{resource_name}' for ETL job '{id}'.")

            if settings.KUBE_POD_STARTUP_TIMEOUT_SECONDS > 0:
                # After successful submission, briefly monitor the pod for critical startup errors.
                try:
                    self._verify_pod_startup(id, timeout_seconds=settings.KUBE_POD_STARTUP_TIMEOUT_SECONDS)
                    logger.info(f"Pod for job '{id}' started successfully without critical issues.")
                except (ImagePullError, StartupTimeoutError) as verification_error:
                    logger.error(f"Post-submission verification failed for job '{id}': {verification_error}")
                    self._delete_k8s_job_by_name(
                        resource_name,
                        uid=created_job.metadata.uid if created_job.metadata else None,
                        wait_for_deletion=False,
                    )
                    raise HTTPException(status_code=400, detail=str(verification_error)) from None

            self._prune_jobs()
            return JobStatusResponse(job_id=id, job_name=name, status=JobStatus.PENDING, message=f"Job submitted to Kubernetes as '{resource_name}'.")
        except ApiException as e:
            if e.status == 409:
                logger.info(f"Concurrent submission detected: Kubernetes Job '{resource_name}' already exists. Treating as success.")
                return JobStatusResponse(job_id=id, job_name=name, status=JobStatus.PENDING, message=f"Job already submitted to Kubernetes as '{resource_name}'.")

            logger.error(f"Kubernetes API error while submitting job '{id}': {e.reason}")
            if created_job is not None:
                with suppress(ApiException):
                    self._delete_k8s_job_by_name(
                        resource_name,
                        uid=created_job.metadata.uid if created_job.metadata else None,
                        wait_for_deletion=False,
                    )
            raise HTTPException(status_code=e.status, detail=f"Failed to submit job: {e.reason}")
    
    def stop_job(self, id: str) -> JobStatusResponse:
        job = self._get_job_by_id(id)
        if not job:
            return JobStatusResponse(job_id=id, status=JobStatus.UNKNOWABLE, message="Job not found.")

        current_status = self._get_status_from_k8s_job(job)
        if current_status.is_end_state():
             return JobStatusResponse(job_id=id, status=current_status, message="Job is already in a terminal state.")

        resource_name = job.metadata.name
        job_name = job.metadata.labels.get(f"{self._normalize_k8s_name(settings.PROJECT_NAME)}/job-name")

        try:
            patch_body = {"spec": {"suspend": True}}
            self.batch_v1_api.patch_namespaced_job(name=resource_name, namespace=self.namespace, body=patch_body)
            logger.info(f"Successfully suspended Kubernetes Job '{resource_name}' for job ID '{id}'.")
            return JobStatusResponse(job_id=id, job_name=job_name, status=JobStatus.CANCELING, message="Job stop request accepted and is being processed.")
        except ApiException as e:
            logger.error(f"Failed to suspend job '{id}': {e.reason}")
            raise HTTPException(status_code=e.status, detail=f"Could not suspend job '{id}': {e.reason}")
        
    def delete_job(self, id: str) -> JobStatusResponse:
        self._delete_job_resources(id, wait_for_deletion=False)
        return JobStatusResponse(job_id=id, status=JobStatus.UNKNOWABLE, message="Job deletion request accepted and is being processed.")
    
    def get_job_name(self, job_id: str) -> t.Optional[str]:
        job = self._get_job_by_id(job_id)
        if job:
            return job.metadata.labels.get(f"{self._normalize_k8s_name(settings.PROJECT_NAME)}/job-name")
        return None

    def get_job_status(self, id: str) -> JobStatus:
        job = self._get_job_by_id(id)
        if not job:
            return JobStatus.UNKNOWABLE
        status = self._get_status_from_k8s_job(job)
        if status == JobStatus.PENDING and job.metadata and job.metadata.name:
            if self._get_pod_waiting_error(job.metadata.name) is not None:
                return JobStatus.FAILED
        return status

    def _get_status_from_k8s_job(self, job: client.V1Job) -> JobStatus:
        if not job or not job.status:
            return JobStatus.UNKNOWABLE
        
        status: V1JobStatus = job.status
        if status.conditions:
            def get_transition_time(condition: client.V1JobCondition) -> datetime:
                return condition.last_transition_time or datetime.min.replace(tzinfo=timezone.utc)
            sorted_conditions = sorted(
                status.conditions,
                key=get_transition_time,
                reverse=True
            )
            condition: V1JobCondition
            for condition in sorted_conditions:
                if condition.type == "Complete" and condition.status == "True":
                    return JobStatus.FINISHED
                if (condition.type == "Failed" or condition.type == "FailureTarget") and condition.status == "True":
                    return JobStatus.FAILED
                if condition.type == "Suspended" and condition.status == "True":
                    return JobStatus.CANCELED

        # If no terminal condition is found, fall back to the pod counters.
        if status.terminating and status.terminating > 0: return JobStatus.CANCELING
        if status.failed and status.failed > 0: return JobStatus.FAILING
        if status.succeeded and status.succeeded > 0: return JobStatus.FINISHED
        if status.active and status.active > 0:
            if status.ready and status.ready > 0:
                return JobStatus.RUNNING
            return JobStatus.PENDING
        return JobStatus.CREATED
    
    @staticmethod
    def _get_job_end_time(job: t.Optional[V1Job]) -> t.Optional[datetime]:
        if not job or not job.status:
            return None

        status: V1JobStatus = job.status
        if status.completion_time and isinstance(status.completion_time, datetime):
            return status.completion_time
        if status.conditions:
            terminal_times = []
            condition: V1JobCondition
            for condition in status.conditions:
                if condition.status == "True" \
                and condition.type in ("Complete", "Failed", "FailureTarget", "Suspended") \
                and isinstance(condition.last_transition_time, datetime):
                    terminal_times.append(condition.last_transition_time)
            if terminal_times:
                return max(terminal_times)

        return None
    
    def _get_job_info(
        self,
        job: V1Job,
        prefetched_pods: t.Optional[t.Dict[str, client.V1Pod]] = None,
    ) -> JobInfoResponse:
        """Gets detailed job info from a Kubernetes Job object without per-job pod queries when prefetched."""
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        labels = job.metadata.labels or {}
        normalized_id = labels.get(f"{app_name_label}/job-id", "unknown")
        job_name = labels.get(f"{app_name_label}/job-name")
        status = self._get_status_from_k8s_job(job)

        start_time_str = None
        if job.status and job.status.start_time and isinstance(job.status.start_time, datetime):
            start_time_str = job.status.start_time.isoformat()

        finish_time_obj = self._get_job_end_time(job)
        finish_time_str = finish_time_obj.isoformat() if finish_time_obj else None
        message = f"Job is currently {str(status).lower()}."

        if status == JobStatus.PENDING and job.metadata and job.metadata.name:
            if prefetched_pods is not None:
                startup_err = self._extract_pod_waiting_error(prefetched_pods.get(job.metadata.name))
            else:
                startup_err = self._get_pod_waiting_error(job.metadata.name)
            if startup_err is not None:
                status = JobStatus.FAILED
                message = startup_err

        return JobInfoResponse(
            job_id=normalized_id,
            job_name=job_name,
            status=status,
            message=message,
            start_time=start_time_str,
            finish_time=finish_time_str,
        )

    @staticmethod
    def _extract_pod_waiting_error(pod: t.Optional[client.V1Pod]) -> t.Optional[str]:
        """Extracts unrecoverable container startup/image pull error from a V1Pod if present."""
        if not pod or not pod.status or not pod.status.container_statuses:
            return None
        for cs in pod.status.container_statuses:
            if cs.state and cs.state.waiting and cs.state.waiting.reason in K8S_FATAL_WAITING_REASONS:
                reason = cs.state.waiting.reason
                if reason == "CreateContainerConfigError" and pod.metadata and pod.metadata.creation_timestamp:
                    created_ts = pod.metadata.creation_timestamp
                    if created_ts.tzinfo is None:
                        created_ts = created_ts.replace(tzinfo=timezone.utc)
                    if (datetime.now(timezone.utc) - created_ts).total_seconds() < _CONFIG_ERROR_GRACE_SECONDS:
                        continue
                detail = cs.state.waiting.message or reason
                return f"Container '{cs.image}' failed to start ({reason}): {detail}"
        return None

    def _get_pod_waiting_error(self, k8s_job_name: str) -> t.Optional[str]:
        """Inspects a PENDING job's pod for unrecoverable container startup/image pull errors."""
        return self._extract_pod_waiting_error(self._get_pod_for_k8s_job(k8s_job_name))

    def _prefetch_pods_for_pending(
        self,
        jobs: t.Iterable[V1Job],
    ) -> t.Dict[str, client.V1Pod]:
        """Performs at most one batched Pod query across all PENDING jobs to prevent N+1 Pod lookups."""
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        pending_job_names: t.Set[str] = set()
        for job in jobs:
            if self._get_status_from_k8s_job(job) == JobStatus.PENDING:
                if job.metadata and job.metadata.name:
                    pending_job_names.add(job.metadata.name)

        if not pending_job_names:
            return {}

        if len(pending_job_names) <= 50:
            pod_selector = f"job-name in ({','.join(sorted(pending_job_names))})"
        else:
            pod_selector = f"app.kubernetes.io/managed-by={app_name_label}"

        try:
            pods = self.core_v1_api.list_namespaced_pod(self.namespace, label_selector=pod_selector).items
        except ApiException as e:
            logger.warning(f"Failed to prefetch pods for pending jobs: {e.reason}")
            return {}

        pods_by_job_name: t.Dict[str, client.V1Pod] = {}
        for pod in sorted(
            pods,
            key=lambda p: getattr(p.metadata, "creation_timestamp", None)
            or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        ):
            p_labels = (pod.metadata.labels or {}) if pod.metadata else {}
            k8s_job_name = p_labels.get("job-name")
            if k8s_job_name and k8s_job_name not in pods_by_job_name:
                pods_by_job_name[k8s_job_name] = pod
        return pods_by_job_name

    def get_job_info(self, id: str) -> JobInfoResponse:
        job = self._get_job_by_id(id)
        if not job:
            return JobInfoResponse(job_id=id, status=JobStatus.UNKNOWABLE)

        return self._get_job_info(job)

    def get_batch_job_info(self, ids: t.List[str]) -> t.Dict[str, JobInfoResponse]:
        if not ids:
            return {}

        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        target_ids = {self._normalize_label_value(raw_id) for raw_id in ids}

        label_selector = f"app.kubernetes.io/managed-by={app_name_label}"
        if len(target_ids) <= 50:
            label_selector += f",{app_name_label}/job-id in ({','.join(sorted(target_ids))})"

        try:
            jobs = self.batch_v1_api.list_namespaced_job(self.namespace, label_selector=label_selector).items
        except ApiException as e:
            logger.error(f"Could not batch-fetch Kubernetes jobs: {e.reason}")
            return {raw_id: JobInfoResponse(job_id=raw_id, status=JobStatus.UNKNOWABLE) for raw_id in ids}

        matched_jobs: t.Dict[str, V1Job] = {}
        for job in sorted(
            jobs,
            key=lambda j: getattr(j.metadata, "creation_timestamp", None)
            or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        ):
            labels = (job.metadata.labels or {}) if job.metadata else {}
            id_in_label = labels.get(f"{app_name_label}/job-id")
            if not id_in_label or id_in_label not in target_ids:
                continue
            if id_in_label not in matched_jobs:
                matched_jobs[id_in_label] = job

        prefetched_pods = self._prefetch_pods_for_pending(matched_jobs.values())
        result: t.Dict[str, JobInfoResponse] = {}
        for raw_id in ids:
            normalized_id = self._normalize_label_value(raw_id)
            chosen_job = matched_jobs.get(normalized_id)
            if chosen_job is not None:
                result[raw_id] = self._get_job_info(chosen_job, prefetched_pods=prefetched_pods)
            else:
                # If a watched job is missing from list_namespaced_job, it was deleted.
                result[raw_id] = JobInfoResponse(job_id=raw_id, status=JobStatus.UNKNOWABLE)

        return result
    
    def get_job_metrics(self, id: str) -> JobMetricsResponse:
        pod = self._get_pod_for_job(id)
        if not pod:
            logger.debug(f"No active or recent pod found for job '{id}' to fetch metrics.")
            return JobMetricsResponse()

        if settings.METRICS_PROVIDER.lower() == "prometheus":
            logger.debug(f"Fetching metrics for pod '{pod.metadata.name}' from Prometheus.")
            return self._get_metrics_from_prometheus(pod)
        else: # Default to 'metrics-api'
            logger.debug(f"Fetching metrics for pod '{pod.metadata.name}' from Metrics API.")
            return self._get_metrics_from_api(pod)
        
    def _get_metrics_from_api(self, pod: V1Pod) -> JobMetricsResponse:
        """
        Fetches basic resource metrics (CPU, Memory) from the Kubernetes Metrics API.
        Requires the 'metrics-server' to be installed.
        """
        pod_name = pod.metadata.name
        try:
            metrics = self.custom_objects_api.get_namespaced_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                namespace=self.namespace,
                plural="pods",
                name=pod_name,
            )
        except ApiException as e:
            if e.status == 404:
                logger.warning(
                    f"Metrics API endpoint not found for pod '{pod_name}'. "
                    "Ensure the Kubernetes Metrics Server is installed and running."
                )
            else:
                logger.error(
                    f"API error fetching metrics for pod '{pod_name}': {e.reason}"
                )
            return JobMetricsResponse()
        except Exception as e:
            logger.error(f"Unexpected error fetching metrics for pod '{pod_name}': {e}")
            return JobMetricsResponse()

        cpu_usage_cores = 0.0
        memory_usage_bytes = 0
        if "containers" in metrics and metrics["containers"]:
            for container_metrics in metrics["containers"]:
                usage = container_metrics.get("usage", {})
                
                # Parse CPU: '10253456n' (nanocores) -> 0.01025... cores
                cpu_str = usage.get("cpu", "0n")
                if cpu_str.endswith('n'):
                    cpu_usage_cores += int(cpu_str[:-1]) / 1e9 # Convert nanocores to cores
                elif cpu_str.endswith('u'):
                    cpu_usage_cores += int(cpu_str[:-1]) / 1e6 # Convert microcores to cores
                elif cpu_str.endswith('m'):
                    cpu_usage_cores += int(cpu_str[:-1]) / 1e3 # Convert millicores to cores
                else:
                    cpu_usage_cores += float(cpu_str)

                # Parse Memory: '134567Ki' (kibibytes) -> bytes
                mem_str = usage.get("memory", "0Ki")
                if mem_str.endswith('Ki'):
                    memory_usage_bytes += int(mem_str[:-2]) * 1024
                elif mem_str.endswith('Mi'):
                    memory_usage_bytes += int(mem_str[:-2]) * 1024**2
                elif mem_str.endswith('Gi'):
                    memory_usage_bytes += int(mem_str[:-2]) * 1024**3
                else: # Assume bytes if no suffix
                    with suppress(ValueError):
                        memory_usage_bytes += int(mem_str)

        # This represents the number of cores being used.
        cpu_usage_percent = cpu_usage_cores * 100

        return JobMetricsResponse(
            cpu_usage_percent=cpu_usage_percent,
            memory_usage_bytes=memory_usage_bytes,
        )
    
    def _get_metrics_from_prometheus(self, pod: V1Pod) -> JobMetricsResponse:
        """
        Fetches rich metrics from a Prometheus instance. Requires a Prometheus
        stack (like prometheus-operator) and node-exporter to be running.
        """
        pod_name = pod.metadata.name
        pod_ip = pod.status.pod_ip
        
        if not pod_ip:
            logger.warning(f"Pod '{pod_name}' has no IP address. Cannot query Prometheus for metrics.")
            return JobMetricsResponse()

        try:
            # Note: The 'instance' label in Prometheus often corresponds to the node's IP and a port.
            # We will query by pod name. The exact PromQL queries might need tuning
            # based on your specific Prometheus label configuration (e.g., from prometheus-operator).
            
            # These queries are adapted for a specific pod.
            queries = {
                "cpu_usage": f'sum(rate(container_cpu_usage_seconds_total{{pod="{pod_name}",namespace="{self.namespace}"}}[5m]))',
                "memory_used": f'sum(container_memory_usage_bytes{{pod="{pod_name}",namespace="{self.namespace}"}})',
                "disk_read_throughput": f'sum(rate(container_fs_reads_bytes_total{{pod="{pod_name}",namespace="{self.namespace}"}}[5m]))',
                "disk_write_throughput": f'sum(rate(container_fs_writes_bytes_total{{pod="{pod_name}",namespace="{self.namespace}"}}[5m]))',
                "network_rx": f'sum(rate(container_network_receive_bytes_total{{pod="{pod_name}",namespace="{self.namespace}"}}[5m]))',
                "network_tx": f'sum(rate(container_network_transmit_bytes_total{{pod="{pod_name}",namespace="{self.namespace}"}}[5m]))',
            }
            results = {k: self._query_prometheus(q) for k, q in queries.items()}

            def get_value(result: list) -> float:
                return float(result[0]['value'][1]) if result and result[0] else 0.0

            cpu_cores = get_value(results.get("cpu_usage"))
            mem_bytes = get_value(results.get("memory_used"))
            read_bytes_sec = get_value(results.get("disk_read_throughput"))
            write_bytes_sec = get_value(results.get("disk_write_throughput"))
            
            # Note: Prometheus doesn't provide IOPS directly in the same way. Rate of completion is a good proxy.   
            return JobMetricsResponse(
                cpu_usage_percent=cpu_cores * 100,
                memory_usage_bytes=mem_bytes,
                volume_bytes=None, 
                read_bytes_per_second=read_bytes_sec,
                write_bytes_per_second=write_bytes_sec,
                # TODO: IOPS requires different queries, often from node_exporter
                read_iops=None,
                write_iops=None
            )

        except Exception as e:
            logger.error(f"Failed to query or parse Prometheus metrics for pod '{pod_name}': {e}", exc_info=True)
            return JobMetricsResponse()

    def _query_prometheus(self, promql: str) -> t.Optional[dict]:
        if not settings.PROMETHEUS_URL:
            logger.warning("PROMETHEUS_URL is not set. Cannot query Prometheus.")
            return None
        
        try:
            url = f"{settings.PROMETHEUS_URL}/api/v1/query"
            response = requests.get(url, params={'query': promql}, timeout=10)
            response.raise_for_status()
            data = response.json()
            if data.get("status") == "success":
                return data['data']['result']
            else:
                logger.error(f"Prometheus query failed with status '{data.get('status')}': {data.get('error')}")
                return None
        except requests.exceptions.RequestException as e:
            logger.error(f"HTTP request to Prometheus failed: {e}")
            return None
    
    def get_job_logs(self, id: str,
                     tail: t.Optional[int] = None, since: t.Optional[int] = None,
                     stdout: t.Optional[bool] = True, stderr: t.Optional[bool] = True,
                     timestamps: t.Optional[bool] = False) -> t.Optional[str]:
        if not stdout and not stderr:
            return ""
        
        pod = self._get_pod_for_job(id)
        if not pod:
            # Fallback: Pod is gone.
            fallback_logs = self._get_fallback_logs(id, tail, since, timestamps)
            if fallback_logs is not None:
                return fallback_logs

            raise HTTPException(status_code=404, detail=f"Job with ID '{id}' does not exist or was removed.")
        
        # Query the K8s API directly
        since_seconds_param = None
        if since is not None:
            try:
                now_utc = datetime.now(timezone.utc)
                since_dt_utc = datetime.fromtimestamp(since, tz=timezone.utc)
                duration_seconds = (now_utc - since_dt_utc).total_seconds()

                if duration_seconds < 0:
                    logger.warning(f"The 'since' timestamp for job '{id}' is in the future. Returning all logs.")
                else:
                    since_seconds_param = int(duration_seconds)
            except (ValueError, TypeError) as e:
                logger.error(f"Invalid 'since' timestamp provided for job '{id}': {since}. Error: {e}")
                raise HTTPException(status_code=400, detail=f"Invalid 'since' timestamp: {since}. Must be a valid UNIX timestamp.")
        
        try:
            response: HTTPResponse = self.core_v1_api.read_namespaced_pod_log(
                name=pod.metadata.name, namespace=self.namespace,
                tail_lines=tail, since_seconds=since_seconds_param, timestamps=timestamps,
                _preload_content=False,
            )
            raw_bytes = response.data
            return raw_bytes.decode('utf-8', errors='replace')
        except ApiException as e:
            # Fallback: Pod was deleted between discovery and reading
            if e.status == 404:
                fallback_logs = self._get_fallback_logs(id, tail, since, timestamps)
                if fallback_logs is not None:
                    return fallback_logs

            error_detail = f"Could not retrieve logs for job '{id}': {e.reason}"
            if e.status == 400: # Bad Request, e.g., pod is still creating
                error_detail = f"Logs for job '{id}' are not yet available. The pod may still be initializing."
            raise HTTPException(status_code=e.status, detail=error_detail)

    def _get_fallback_logs(self, id: str,
                           tail: t.Optional[int] = None, since: t.Optional[int] = None,
                           timestamps: t.Optional[bool] = False,
    ) -> t.Optional[str]:
        """Routes historical log requests to the configured LOGS_PROVIDER."""
        if self.logs_provider == "victorialogs" and self.vlogs_client:
            job = self._get_job_by_id(id)
            if job:
                exact_job_name = job.metadata.name
                stream_filter = f'{{kubernetes.pod_namespace="{self.namespace}", kubernetes.pod_name=~"{exact_job_name}-.*"}}'
            else:
                id_norm = self._normalize_k8s_name(id)
                stream_filter = f'{{kubernetes.pod_namespace="{self.namespace}", kubernetes.pod_name=~".*-{id_norm}-.*"}}'

            start_time = None
            if since is not None:
                start_time = datetime.fromtimestamp(since, tz=timezone.utc)
            elif job and job.status and job.status.start_time:
                start_time = job.status.start_time

            end_time = self._get_job_end_time(job)

            records = self.vlogs_client.query_logs(
                filter_query=stream_filter,
                tail=tail,
                start_time=start_time,
                end_time=end_time,
            )
            if not records:
                return None

            if timestamps:
                lines = [f"{r.get('_time', '')} {r.get('_msg', '')}" for r in records]
            else:
                lines = [r.get("_msg", "") for r in records]
            
            return "\n".join(lines)
            
        return None
    
    def list_jobs(self, sparse: t.Optional[bool] = True, name: t.Optional[str] = None) -> t.List[t.Dict[str, t.Any]]:
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        label_selector = f"app.kubernetes.io/managed-by={app_name_label}"
        if name:
            label_selector += f",{app_name_label}/job-name={self._normalize_k8s_name(name)}"
        
        try:
            jobs = self.batch_v1_api.list_namespaced_job(self.namespace, label_selector=label_selector).items
            prefetched_pods = self._prefetch_pods_for_pending(jobs) if not sparse else None
            result = []
            job: V1Job
            for job in jobs:
                job_metadata: V1ObjectMeta = job.metadata
                # Should be de-normalized in a real app
                id_in_label = job_metadata.labels.get(f"{app_name_label}/job-id")
                if not id_in_label: continue
                
                if sparse:
                    start_time = job_metadata.creation_timestamp
                    start_time_str = start_time.isoformat() if start_time else None
                    result.append({
                        "job_id": id_in_label,
                        "job_name": job_metadata.labels.get(f"{app_name_label}/job-name"),
                        "start_time": start_time_str,
                        "job_mode": job_metadata.labels.get(f"{app_name_label}/job-mode", str(JobMode.BATCH).lower()).upper(),
                    })
                else:
                    # Uses _get_job_info safely without triggering any recursive K8s API queries
                    result.append(self._get_job_info(job, prefetched_pods=prefetched_pods).model_dump())
            return result
        except ApiException as e:
            logger.error(f"Could not list Kubernetes jobs: {e.reason}")
            return []

    async def run_disposable_job(self, config: Config, temp_job_name: t.Optional[str] = "Temp job") -> DataFetchResponse:
        temp_id = f"temp-{os.urandom(4).hex()}"
        resource_name = self._normalize_k8s_name(f"{temp_job_name}{self._SEPARATOR}{temp_id}")
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        labels = {
            "app.kubernetes.io/managed-by": f"{app_name_label}-temp",
            f"{app_name_label}/job-id": self._normalize_label_value(temp_id),
        }
        
        # We need to run the blocking k8s calls in a separate thread
        def _run_disposable_job_sync():
            try:
                # Create resources
                job_object = self._create_k8s_job_object(resource_name, labels, config, ttl_override=60) # Short TTL for temp jobs
                created_job = self.batch_v1_api.create_namespaced_job(namespace=self.namespace, body=job_object)
                self._create_job_configurations(resource_name, labels, config, owner=created_job)

                # Watch for completion
                w = watch.Watch()
                final_status = None
                for event in w.stream(
                    self.batch_v1_api.list_namespaced_job,
                    namespace=self.namespace,
                    field_selector=f"metadata.name={resource_name}",
                    timeout_seconds=settings.TEMP_JOB_TIMEOUT_SECONDS
                ):
                    job_status: V1JobStatus = event['object'].status
                    if (job_status.succeeded and job_status.succeeded > 0) or \
                       (job_status.failed and job_status.failed > 0):
                        final_status = self._get_status_from_k8s_job(event['object'])
                        w.stop()
                        break
                
                try:
                    logs = self.get_job_logs(temp_id)
                except HTTPException:
                    logs = "Logs unavailable. Pod was not created, stuck in Pending, or was already deleted."
                if final_status is None:
                    error_msg = "Temp job did not complete within the timeout."
                    return DataFetchResponse(
                        success=False,
                        detail=error_msg,
                        logs=logs,
                    )

                log_parser = PySparkLogParser()
                if final_status != JobStatus.FINISHED:
                    short_err_logs = logs
                    last_exception = log_parser.parse_last_exception(logs)
                    if last_exception and last_exception.get("message"):
                        short_err_logs = last_exception["message"]
                    return DataFetchResponse(
                        success=False,
                        detail=short_err_logs,
                        logs=logs,
                    )

                parsed_data = log_parser.parse_json_data_with_delimiters(logs, DATA_START_DELIMITER, DATA_END_DELIMITER)
                if parsed_data is not None:
                    logger.debug(f"{temp_job_name} ran successfully.")
                    return DataFetchResponse(
                        success=True,
                        data=parsed_data,
                        detail=f"{temp_job_name} ran successfully.",
                        logs=log_parser.redact_delimited_content(logs, DATA_START_DELIMITER, DATA_END_DELIMITER, replacement_text=""),
                    )
                else:
                    error_msg = "Data fetch failed or data not found."
                    return DataFetchResponse(
                        success=False,
                        detail=error_msg,
                        logs=logs,
                    )
            finally:
                self._delete_job_resources(temp_id, wait_for_deletion=False)

        try:
            return await asyncio.to_thread(_run_disposable_job_sync)
        except Exception as e:
            logger.error(f"Error running disposable job '{resource_name}': {traceback.format_exc()}")
            return DataFetchResponse(success=False, detail=str(e), logs=traceback.format_exc())
        
    def _redact_config_values(self, data: t.Any, current_key: str = "") -> t.Any:
        """
        Recursively replaces sensitive values in the configuration dictionary
        with '<REDACTED>' placeholders based on the REDACTION_PATTERN regex.
        """
        if isinstance(data, dict):
            return {k: self._redact_config_values(v, k) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._redact_config_values(item, current_key) for item in data]
        else:
            # Check if the current key exists and matches the sensitive pattern
            if current_key and self._REDACT_REGEX.search(current_key):
                return "<REDACTED>"
            return data

    def _create_job_configurations(self, resource_name: str, labels: dict, config: Config, owner: client.V1Job):
        """
        Creates two resources:
        1. A Secret containing the actual unredacted configuration (mounted to the Pod).
        2. A shadow ConfigMap containing redacted configurations (for developer visibility).
        """
        config_as_dict = json.loads(config.json())
        config_yaml_str = yaml.dump(config_as_dict)
        encoded_config = base64.b64encode(config_yaml_str.encode('utf-8')).decode('utf-8')

        redacted_dict = self._redact_config_values(config_as_dict)
        redacted_yaml_str = yaml.dump(redacted_dict)

        owner_metadata: V1ObjectMeta = owner.metadata
        owner_reference = client.V1OwnerReference(
            api_version=owner.api_version or "batch/v1", kind=owner.kind or "Job",
            name=owner_metadata.name, uid=owner_metadata.uid,
            block_owner_deletion=True
        )
        
        # Create Secret
        metadata = client.V1ObjectMeta(
            name=resource_name, labels=labels, owner_references=[owner_reference]
        )
        secret = client.V1Secret(
            api_version="v1", kind="Secret", type="Opaque", metadata=metadata, data={"config.yaml": encoded_config}
        )
        try:
            self.core_v1_api.create_namespaced_secret(namespace=self.namespace, body=secret)
        except ApiException as e:
            if e.status != 409:
                raise
            existing_secret = self._get_secret_by_name(resource_name)
            if existing_secret is None:
                self.core_v1_api.create_namespaced_secret(namespace=self.namespace, body=secret)
            else:
                existing_refs = (existing_secret.metadata.owner_references or []) if existing_secret.metadata else []
                if any(ref.uid == owner_metadata.uid for ref in existing_refs):
                    pass
                elif existing_secret.metadata and existing_secret.metadata.deletion_timestamp is None and not self._is_owned_by_live_job(existing_secret.metadata):
                    secret.metadata.resource_version = existing_secret.metadata.resource_version
                    self.core_v1_api.replace_namespaced_secret(name=resource_name, namespace=self.namespace, body=secret)
                else:
                    raise

        # Create Shadow ConfigMap
        debug_metadata = client.V1ObjectMeta(
            name=f"{resource_name}-debug", labels=labels, owner_references=[owner_reference]
        )
        config_map = client.V1ConfigMap(
            api_version="v1", kind="ConfigMap", metadata=debug_metadata, data={"config-structure.yaml": redacted_yaml_str}
        )
        try:
            self.core_v1_api.create_namespaced_config_map(namespace=self.namespace, body=config_map)
        except ApiException as e:
            if e.status != 409:
                raise
            existing_cm = self._get_config_map_by_name(f"{resource_name}-debug")
            if existing_cm is None:
                self.core_v1_api.create_namespaced_config_map(namespace=self.namespace, body=config_map)
            else:
                existing_refs = (existing_cm.metadata.owner_references or []) if existing_cm.metadata else []
                if any(ref.uid == owner_metadata.uid for ref in existing_refs):
                    pass
                elif existing_cm.metadata and existing_cm.metadata.deletion_timestamp is None and not self._is_owned_by_live_job(existing_cm.metadata):
                    config_map.metadata.resource_version = existing_cm.metadata.resource_version
                    self.core_v1_api.replace_namespaced_config_map(name=f"{resource_name}-debug", namespace=self.namespace, body=config_map)
                else:
                    raise

    def _get_secret_by_name(self, resource_name: str) -> t.Optional[client.V1Secret]:
        try:
            return self.core_v1_api.read_namespaced_secret(name=resource_name, namespace=self.namespace)
        except ApiException as e:
            if e.status == 404:
                return None
            raise # Re-raise other API errors

    def _get_config_map_by_name(self, resource_name: str) -> t.Optional[client.V1ConfigMap]:
        try:
            return self.core_v1_api.read_namespaced_config_map(name=resource_name, namespace=self.namespace)
        except ApiException as e:
            if e.status == 404:
                return None
            raise

    def _is_owned_by_live_job(self, metadata: t.Optional[client.V1ObjectMeta]) -> bool:
        if not metadata or not metadata.owner_references:
            return False
        for ref in metadata.owner_references:
            if ref.kind != "Job" or not ref.name:
                continue
            try:
                owner_job = self.batch_v1_api.read_namespaced_job(name=ref.name, namespace=self.namespace)
                if owner_job.metadata and (not ref.uid or owner_job.metadata.uid == ref.uid):
                    return True
            except ApiException as e:
                if e.status == 404:
                    continue
                raise
        return False

    def _cleanup_orphaned_config_resources(self, resource_name: str) -> bool:
        """
        Cleans up orphaned Secret/ConfigMap resources only when not owned by a live Job.
        Returns False if an active Job owns the Secret (indicating a concurrent submission).
        """
        existing_secret = self._get_secret_by_name(resource_name)
        if existing_secret:
            if self._is_owned_by_live_job(existing_secret.metadata):
                return False
            logger.warning(f"Found an orphaned Secret '{resource_name}'. Deleting it.")
            secret_uid = existing_secret.metadata.uid if existing_secret.metadata else None
            try:
                self.core_v1_api.delete_namespaced_secret(
                    name=resource_name,
                    namespace=self.namespace,
                    body=client.V1DeleteOptions(
                        preconditions=client.V1Preconditions(uid=secret_uid) if secret_uid else None
                    ),
                )
            except ApiException as e:
                if e.status not in (404, 409):
                    raise

        existing_cm = self._get_config_map_by_name(f"{resource_name}-debug")
        if existing_cm and not self._is_owned_by_live_job(existing_cm.metadata):
            cm_uid = existing_cm.metadata.uid if existing_cm.metadata else None
            try:
                self.core_v1_api.delete_namespaced_config_map(
                    name=f"{resource_name}-debug",
                    namespace=self.namespace,
                    body=client.V1DeleteOptions(
                        preconditions=client.V1Preconditions(uid=cm_uid) if cm_uid else None
                    ),
                )
            except ApiException as e:
                if e.status not in (404, 409):
                    raise

        return True

    def _cleanup_config_resources(self, resource_name: str):
        """Deletes both the execution Secret and the debug ConfigMap."""
        with suppress(ApiException):
            self.core_v1_api.delete_namespaced_secret(name=resource_name, namespace=self.namespace)
        with suppress(ApiException):
            self.core_v1_api.delete_namespaced_config_map(name=f"{resource_name}-debug", namespace=self.namespace)

    def _check_pvc_exists(self, pvc_name: str) -> bool:
        try:
            self.core_v1_api.read_namespaced_persistent_volume_claim(name=pvc_name, namespace=self.namespace)
            logger.debug(f"Confirmed that PVC '{pvc_name}' exists in namespace '{self.namespace}'.")
            return True
        except ApiException as e:
            if e.status == 404:
                logger.warning(f"PVC '{pvc_name}' not found in namespace '{self.namespace}'.")
                return False
            else:
                # For other errors (e.g., permissions), we should fail loudly.
                logger.error(f"API error while checking for PVC '{pvc_name}': {e.reason}")
                raise
    
    def _create_k8s_pod_template_spec(self, resource_name: str, labels: dict, config: Config, command: t.List[str],
                                      checkpoint_dir: t.Optional[str]=None, enable_tty: bool = False,
                                      ) -> client.V1PodTemplateSpec:
        volume_mounts = [
            client.V1VolumeMount(name="config-volume", mount_path="/config", read_only=True)
        ]
        volumes = [
            client.V1Volume(
                name="config-volume", 
                secret=client.V1SecretVolumeSource(secret_name=resource_name),
            )
        ]
        if checkpoint_dir:
            pvc_name = settings.KUBE_CHECKPOINT_PVC_NAME
            logger.info(f"Adding checkpoint volume mount from PVC '{pvc_name}' to path '{checkpoint_dir}'")
            
            volume_mounts.append(
                client.V1VolumeMount(name="checkpoint-volume", mount_path=checkpoint_dir)
            )
            volumes.append(
                client.V1Volume(
                    name="checkpoint-volume",
                    persistent_volume_claim=client.V1PersistentVolumeClaimVolumeSource(claim_name=pvc_name)
                )
            )

        if config.get_executor() and config.get_executor().type_ == "spark":
            if settings.SPARK_EVENT_LOG_ENABLED:
                # Extract local container path (e.g. "file:///tmp/spark-events" -> "/tmp/spark-events")
                log_mount_path = settings.SPARK_EVENT_LOG_DIR.replace("file://", "")
                log_pvc_name = settings.KUBE_LOG_PVC_NAME
                
                volume_mounts.append(
                    client.V1VolumeMount(name="spark-log-volume", mount_path=log_mount_path)
                )
                volumes.append(
                    client.V1Volume(
                        name="spark-log-volume",
                        persistent_volume_claim=client.V1PersistentVolumeClaimVolumeSource(claim_name=log_pvc_name)
                    )
                )

        env_vars = [
            client.V1EnvVar(name="TZ", value=self.host_timezone),
            client.V1EnvVar(
                name="SPARK_LOCAL_IP",
                value_from=client.V1EnvVarSource(
                    field_ref=client.V1ObjectFieldSelector(field_path="status.podIP")
                )
            ),
            client.V1EnvVar(
                name="SPARK_LOCAL_HOSTNAME",
                value_from=client.V1EnvVarSource(
                    field_ref=client.V1ObjectFieldSelector(field_path="status.podIP")
                )
            ),
        ]

        container = client.V1Container(
            name="etl-container", image=settings.JOB_IMAGE_NAME,
            command=["/opt/entrypoint.sh"], # Executes the security fix first
            args=command,
            volume_mounts=volume_mounts,
            env=env_vars,
            image_pull_policy="IfNotPresent",
            tty=enable_tty,
        )
        
        pod_labels = {**labels, "job-name": resource_name}
        
        return client.V1PodTemplateSpec(
            metadata=client.V1ObjectMeta(labels=pod_labels),
            spec=client.V1PodSpec(containers=[container], volumes=volumes, service_account_name=settings.KUBE_SERVICE_ACCOUNT)
        )
    
    def _create_k8s_job_object(self, resource_name: str, labels: dict, config: Config,
                               checkpoint_dir: t.Optional[str]=None,
                               ttl_override: t.Optional[int]=None) -> client.V1Job:
        is_preview = "preview" in resource_name.lower()
        config_path_in_pod = "/config/config.yaml" 
        command = self._build_command(config, config_path_in_pod, is_preview=is_preview)

        pod_template = self._create_k8s_pod_template_spec(resource_name, labels, config, command, checkpoint_dir, enable_tty=not is_preview)
        job_mode = config.job_properties.get("job_mode", JobMode.BATCH)
        
        pod_spec: V1PodSpec = pod_template.spec
        retry_limit = 0
        if job_mode == JobMode.STREAMING and not is_preview:
            retry_limit = settings.STREAMING_JOB_RETRY_LIMIT
            pod_spec.restart_policy = "OnFailure"
        else: # BATCH
            pod_spec.restart_policy = "Never"
            
        ttl_seconds = ttl_override if ttl_override is not None else (settings.PRUNE_JOB_STOPPED_FOR_MINUTES * 60)
        job_spec = client.V1JobSpec(
            template=pod_template,
            backoff_limit=retry_limit,
            ttl_seconds_after_finished=ttl_seconds,
        )
        return client.V1Job(
            api_version="batch/v1", kind="Job",
            metadata=client.V1ObjectMeta(name=resource_name, labels=labels),
            spec=job_spec
        )
    
    def _get_job_by_id(self, raw_id: str) -> t.Optional[client.V1Job]:
        id_in_label = self._normalize_label_value(raw_id)
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        label_selector = f"{app_name_label}/job-id={id_in_label}"
        try:
            jobs = self.batch_v1_api.list_namespaced_job(self.namespace, label_selector=label_selector).items
            return jobs[0] if jobs else None
        except ApiException as e:
            logger.warning(f"API exception while trying to get job for ID '{raw_id}': {e.reason}")
            return None
        
    def _get_pod_for_k8s_job(self, k8s_job_name: str) -> t.Optional[client.V1Pod]:
        pod_label_selector = f"job-name={k8s_job_name}"
        try:
            pods = self.core_v1_api.list_namespaced_pod(self.namespace, label_selector=pod_label_selector).items
            if not pods:
                return None
            pods.sort(
                key=lambda p: getattr(p.metadata, "creation_timestamp", None)
                or datetime.min.replace(tzinfo=timezone.utc),
                reverse=True,
            )
            return pods[0]
        except ApiException:
            return None

    def _get_pod_for_job(self, raw_id: str) -> t.Optional[client.V1Pod]:
        job = self._get_job_by_id(raw_id)
        if not job or not job.metadata or not job.metadata.name:
            return None
        return self._get_pod_for_k8s_job(job.metadata.name)
        
    def _verify_pod_startup(self, raw_id: str, timeout_seconds: int):
        start_time = time.time()
        pod = None
        
        # 1. Find the pod, it might take a moment to be created.
        while time.time() - start_time < timeout_seconds:
            pod = self._get_pod_for_job(raw_id)
            if pod:
                break
            time.sleep(1)
        
        if not pod:
            raise StartupTimeoutError(f"Timed out waiting for pod to be created for job '{raw_id}'.")

        # 2. Monitor the pod's status for critical errors.
        while time.time() - start_time < timeout_seconds:
            try:
                # Get the latest pod status
                pod: V1Pod = self.core_v1_api.read_namespaced_pod(name=pod.metadata.name, namespace=self.namespace)
                
                # Check container statuses for waiting state with image pull errors
                pod_status: V1PodStatus = pod.status
                if pod_status and pod_status.container_statuses:
                    cs: V1ContainerStatus
                    for cs in pod_status.container_statuses:
                        if cs.state and cs.state.waiting:
                            reason = cs.state.waiting.reason
                            if reason in K8S_IMAGE_PULL_ERROR_REASONS:
                                raise ImagePullError(f"Failed to pull image '{cs.image}': {cs.state.waiting.message}")
                
                # If pod is running or completed, verification is successful
                if pod_status.phase in ("Running", "Succeeded"):
                    return
                # If pod has definitively failed for other reasons, stop monitoring
                if pod_status.phase == "Failed":
                    return # Let the regular status check handle this failure type

            except ApiException as e:
                if e.status == 404: # Pod might have been deleted quickly, consider it ok
                    return
                raise # Re-raise other API errors
            
            time.sleep(2)

        raise StartupTimeoutError(f"Timed out waiting for pod of job '{raw_id}' to reach a stable state.")
    
    def _delete_k8s_job_by_name(
        self,
        resource_name: str,
        uid: t.Optional[str] = None,
        wait_for_deletion: bool = True,
    ) -> bool:
        """
        Deletes a Kubernetes Job by name, optionally preconditioned on its UID so a replica
        cannot delete a newer Job created concurrently by another replica.
        Returns True if the targeted Job was deleted (or already absent), False on UID conflict.
        """
        delete_body = client.V1DeleteOptions(
            propagation_policy="Foreground",
            preconditions=client.V1Preconditions(uid=uid) if uid else None,
        )
        try:
            # Issue the delete command
            self.batch_v1_api.delete_namespaced_job(
                name=resource_name,
                namespace=self.namespace,
                body=delete_body,
            )
            logger.info(f"Initiated deletion of Kubernetes Job '{resource_name}'.")

            if not wait_for_deletion:
                return True

            # Poll the API until the job is no longer found (or we time out).
            timeout_seconds = 60
            start_time = time.time()
            while time.time() - start_time < timeout_seconds:
                try:
                    current_job = self.batch_v1_api.read_namespaced_job(
                        name=resource_name,
                        namespace=self.namespace,
                    )
                    if uid and current_job.metadata and current_job.metadata.uid != uid:
                        logger.info(
                            f"Detected concurrent replacement of Job '{resource_name}' "
                            f"(expected uid={uid}, found uid={current_job.metadata.uid})."
                        )
                        return False
                except ApiException as read_err:
                    if read_err.status == 404:
                        logger.info(f"Successfully confirmed deletion of Job '{resource_name}'.")
                        self._cleanup_orphaned_config_resources(resource_name)  # Explicit cleanup fallback
                        return True
                    raise
                time.sleep(1) # Wait 1 second between checks

            logger.error(f"Timed out waiting for job '{resource_name}' to be deleted.")
            raise Exception(f"Deletion timeout for job {resource_name}")

        except ApiException as e:
            if e.status == 404: # Already gone, which is our desired state
                logger.info(f"Job '{resource_name}' was already deleted.")
                return True
            if e.status == 409:
                logger.info(f"Precondition conflict (409) deleting Job '{resource_name}' (uid={uid}): already replaced.")
                return False
            logger.error(f"API Error during deletion or waiting for job '{resource_name}': {e.reason}")
            raise # Re-raise other API errors

    def _delete_job_resources(self, raw_id: str, wait_for_deletion: bool = True):
        job = self._get_job_by_id(raw_id)
        if not job or not job.metadata or not job.metadata.name:
            return
        self._delete_k8s_job_by_name(
            job.metadata.name,
            uid=job.metadata.uid,
            wait_for_deletion=wait_for_deletion,
        )

    def _prune_jobs(self):
        """
        Prunes old jobs based on a configured count per job name.
        Time-based pruning is handled automatically by Kubernetes via `ttlSecondsAfterFinished` set on the Job spec.
        """
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        label_selector = f"app.kubernetes.io/managed-by={app_name_label}"

        try:
            all_jobs = self.batch_v1_api.list_namespaced_job(self.namespace, label_selector=label_selector).items
        except ApiException as e:
            logger.error(f"Failed to list Kubernetes jobs for pruning: {e.reason}")
            return 0

        jobs_by_name = defaultdict(list)
        job: V1Job
        for job in all_jobs:
            job_name = job.metadata.labels.get(f"{app_name_label}/job-name")
            if not job_name:
                continue
            jobs_by_name[job_name].append(job)

        jobs_to_prune_by_count = []
        for name, job_list in jobs_by_name.items():
            keep_cnt = 0
            # Sort jobs by creation time, newest first, for consistent processing
            job_list.sort(key=lambda j: j.metadata.creation_timestamp, reverse=True)
            finished_jobs = []
            prune_candidates = []
            for job in job_list:
                status = self._get_status_from_k8s_job(job)
                if status in {JobStatus.RUNNING, JobStatus.PENDING, JobStatus.FAILING, JobStatus.CANCELING, JobStatus.CREATED}:
                    # Rule: Keep all running containers
                    keep_cnt += 1
                elif status == JobStatus.FINISHED:
                    finished_jobs.append(job)
                else:
                    # Consider all unsuccessful non-running (FAILED, CANCELED, UNKNOWABLE) jobs for deletion
                    prune_candidates.append(job)

            # Rule: If can keep more than 1 container, keep only the last created finished container
            # and remove other finished containers.
            if len(finished_jobs) > 0 and keep_cnt + 2 <= settings.MAX_KEPT_JOBS_PER_NAME:
                keep_cnt += 1
                prune_candidates.extend(finished_jobs[1:])
            else:
                prune_candidates.extend(finished_jobs)

            # Rule: Remove the oldest non-running containers until the limit
            add_keep_cnt = max(settings.MAX_KEPT_JOBS_PER_NAME - keep_cnt, 0)
            for job in prune_candidates[add_keep_cnt:]:
                jobs_to_prune_by_count.append(job)

        total_pruned_count = 0
        job_to_prune: V1Job
        for job_to_prune in jobs_to_prune_by_count:
            try:
                id_in_label = job_to_prune.metadata.labels.get(f"{app_name_label}/job-id")
                logger.info(
                    f"Pruning job '{job_to_prune.metadata.name}' for ID '{id_in_label}' "
                    f"(reason: exceeded count limit of {settings.MAX_KEPT_JOBS_PER_NAME} for job name '{name}')."
                )
                self._delete_k8s_job_by_name(
                    job_to_prune.metadata.name,
                    uid=job_to_prune.metadata.uid,
                    wait_for_deletion=False,
                )
                total_pruned_count += 1
            except Exception as e:
                logger.warning(
                    f"Failed to prune job '{job_to_prune.metadata.name}': {e}",
                    exc_info=settings.LOG_LEVEL == "DEBUG"
                )
        if total_pruned_count > 0:
            logger.debug(f"Count-based pruning finished. Total jobs pruned: {total_pruned_count}.")
        else:
            logger.debug("Count-based pruning finished. No jobs met the criteria for pruning.")
        return total_pruned_count

    def auto_heal_routine(self):
        """
        Global reconciliation routine.
        Finds ALL failed streaming jobs in the namespace and attempts to autonomously heal them.
        """
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        label_selector = f"app.kubernetes.io/managed-by={app_name_label},{app_name_label}/job-mode=streaming"
        
        try:
            jobs = self.batch_v1_api.list_namespaced_job(self.namespace, label_selector=label_selector).items
        except Exception as e:
            logger.error(f"Failed to list jobs for auto-heal reconciliation: {e}")
            return
            
        for job in jobs:
            status = self._get_status_from_k8s_job(job)
            if status == JobStatus.FAILED:
                job_id = job.metadata.labels.get(f"{app_name_label}/job-id")
                if job_id:
                    self.auto_heal_job(job_id)

    def auto_heal_job(self, id: str) -> bool:
        """
        Attempts to autonomously heal a FAILED streaming job if it has proven
        to be healthy for a long time before exhausting its retry limits.
        """
        job = self._get_job_by_id(id)
        if not job: 
            return False

        status = self._get_status_from_k8s_job(job)
        if status != JobStatus.FAILED: 
            return False

        # Ensure this is a STREAMING job
        app_name_label = self._normalize_k8s_name(settings.PROJECT_NAME)
        job_mode = job.metadata.labels.get(f"{app_name_label}/job-mode", "").upper()
        if job_mode != str(JobMode.STREAMING).upper():
            return False

        # Calculate total lifetime of the Job object
        start_time: t.Optional[datetime] = job.status.start_time or job.metadata.creation_timestamp
        end_time: t.Optional[datetime] = self._get_job_end_time(job) or datetime.now(timezone.utc)
        if not start_time or not end_time:
            return False

        uptime_seconds = (end_time - start_time).total_seconds()
        healthy_threshold = settings.STREAMING_HEALTHY_UPTIME_SECONDS

        # If it survived past the threshold before failing, HEAL IT
        if uptime_seconds >= healthy_threshold:
            logger.warning(f"Streaming job '{id}' exhausted K8s retries but had an uptime of {int(uptime_seconds)}s. Auto-healing...")
            try:
                # Recover the original configuration from the Kubernetes Secret
                resource_name = job.metadata.name
                secret = self.core_v1_api.read_namespaced_secret(name=resource_name, namespace=self.namespace)
                
                yaml_str = base64.b64decode(secret.data["config.yaml"]).decode('utf-8')
                config_dict = yaml.load(yaml_str)
                config = Config(**config_dict)

                # Resubmit the job (This automatically deletes the FAILED job and creates a new one)
                self.submit_job(config, id, name=self.get_job_name(id))
                logger.info(f"Successfully auto-healed and resubmitted job '{id}'.")
                return True
            except Exception as e:
                logger.error(f"Failed to auto-heal job '{id}': {e}", exc_info=True)
        
        return False
        
    @staticmethod
    def _normalize_k8s_name(name: str) -> str:
        if not name:
            # Handle empty input gracefully
            return f"unnamed-{os.urandom(4).hex()}"
        name = name.lower()
        # Allows only lowercase letters, numbers, and hyphens.
        name = re.sub(r'[^a-z0-9-]', '-', name)
        # Replaces multiple hyphens with a single one.
        name = re.sub(r'-+', '-', name).strip('-')
        # Kubernetes names must be <= 63 characters.
        return name[:63]

    @staticmethod
    def _normalize_label_value(value: str) -> str:
        if not value:
            return "unknown"
        # Replaces invalid characters with an underscore.
        value = re.sub(r'[^a-zA-Z0-9_.-]', '_', value)
        # Cannot start or end with invalid characters.
        value = value.strip('_.-')
        # Kubernetes label values must be <= 63 characters.
        if not value:
            return "empty"
        return value[:63]

class ImagePullError(Exception):
    pass

class StartupTimeoutError(Exception):
    pass

def get_kubernetes_adapter():
    global _kubernetes_adapter_instance
    if _kubernetes_adapter_instance is None:
        try:
            _kubernetes_adapter_instance = KubernetesAdapter()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Kubernetes adapter not available: {e}")
        
    return _kubernetes_adapter_instance