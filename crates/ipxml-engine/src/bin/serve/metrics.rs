//! Dependency-free Prometheus text exposition for the deployment server.
//!
//! Route labels come from a fixed allow-list so that arbitrary client paths
//! cannot grow the series set without bound.
use std::{collections::BTreeMap, fmt::Write, sync::{Mutex, atomic::{AtomicI64, Ordering}}, time::Duration};

/// Upper bounds, in seconds, of the request duration histogram buckets.
const BUCKETS: [f64; 14] = [0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];

pub const ROUTES: [&str; 6] = ["/health/live", "/health/ready", "/metrics", "/v1/metadata", "/v1/predict", "/v1/stream"];

/// Maps a request path to a bounded label value.
pub fn route_label(path: &str) -> &'static str {
    ROUTES.iter().copied().find(|r| *r == path).unwrap_or("other")
}

#[derive(Default)]
struct Histogram { buckets: [u64; BUCKETS.len()], count: u64, sum: f64 }

#[derive(Default)]
struct Inner {
    requests: BTreeMap<(&'static str, u16), u64>,
    durations: BTreeMap<&'static str, Histogram>,
}

#[derive(Default)]
pub struct Metrics {
    inner: Mutex<Inner>,
    pub in_flight: AtomicI64,
    /// SSE responses whose body is still open.
    pub active_streams: AtomicI64,
}

/// Decrements the in-flight gauge even when the client disconnects and the
/// request future is dropped before completion.
pub struct InFlight<'a>(&'a Metrics);
impl<'a> InFlight<'a> {
    pub fn new(metrics: &'a Metrics) -> Self { metrics.in_flight.fetch_add(1, Ordering::Relaxed); Self(metrics) }
}
impl Drop for InFlight<'_> {
    fn drop(&mut self) { self.0.in_flight.fetch_sub(1, Ordering::Relaxed); }
}

pub struct Gauges { pub workers: usize, pub available_workers: usize, pub ready: bool, pub draining: bool, pub uptime_seconds: f64 }

impl Metrics {
    pub fn observe(&self, route: &'static str, status: u16, elapsed: Duration) {
        // Metrics must never take the server down: a poisoned lock is recovered.
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        *inner.requests.entry((route, status)).or_default() += 1;
        if matches!(route, "/v1/predict" | "/v1/stream") {
            let seconds = elapsed.as_secs_f64();
            let h = inner.durations.entry(route).or_default();
            h.count += 1;
            h.sum += seconds;
            for (bucket, bound) in h.buckets.iter_mut().zip(BUCKETS) {
                if seconds <= bound { *bucket += 1; }
            }
        }
    }

    pub fn render(&self, gauges: &Gauges) -> String {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = String::new();
        out.push_str("# HELP ipxml_requests_total HTTP requests by route and status code.\n# TYPE ipxml_requests_total counter\n");
        for ((route, status), n) in &inner.requests {
            let _ = writeln!(out, "ipxml_requests_total{{route=\"{route}\",status=\"{status}\"}} {n}");
        }
        out.push_str("# HELP ipxml_request_duration_seconds Time until response headers for inference routes. For /v1/stream this excludes the streamed body.\n# TYPE ipxml_request_duration_seconds histogram\n");
        for (route, h) in &inner.durations {
            for (bound, n) in BUCKETS.iter().zip(h.buckets) {
                let _ = writeln!(out, "ipxml_request_duration_seconds_bucket{{route=\"{route}\",le=\"{bound}\"}} {n}");
            }
            let _ = writeln!(out, "ipxml_request_duration_seconds_bucket{{route=\"{route}\",le=\"+Inf\"}} {}", h.count);
            let _ = writeln!(out, "ipxml_request_duration_seconds_sum{{route=\"{route}\"}} {}", h.sum);
            let _ = writeln!(out, "ipxml_request_duration_seconds_count{{route=\"{route}\"}} {}", h.count);
        }
        let gauge = |out: &mut String, name: &str, help: &str, value: String| {
            let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {value}\n");
        };
        gauge(&mut out, "ipxml_requests_in_flight", "Requests currently being handled.", self.in_flight.load(Ordering::Relaxed).to_string());
        gauge(&mut out, "ipxml_streams_active", "Open /v1/stream response bodies.", self.active_streams.load(Ordering::Relaxed).to_string());
        gauge(&mut out, "ipxml_workers", "Configured warm inference workers.", gauges.workers.to_string());
        gauge(&mut out, "ipxml_workers_available", "Idle warm inference workers.", gauges.available_workers.to_string());
        gauge(&mut out, "ipxml_ready", "1 when the deployment accepts traffic.", u8::from(gauges.ready).to_string());
        gauge(&mut out, "ipxml_draining", "1 after a shutdown signal was received.", u8::from(gauges.draining).to_string());
        gauge(&mut out, "ipxml_uptime_seconds", "Seconds since process start.", format!("{:.3}", gauges.uptime_seconds));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_paths_share_one_label() {
        assert_eq!(route_label("/v1/predict"), "/v1/predict");
        assert_eq!(route_label("/v1/predict/../../etc"), "other");
        assert_eq!(route_label("/random-12345"), "other");
    }

    #[test]
    fn renders_counters_and_cumulative_histogram() {
        let m = Metrics::default();
        m.observe("/v1/predict", 200, Duration::from_millis(3));
        m.observe("/v1/predict", 200, Duration::from_millis(40));
        m.observe("/v1/predict", 400, Duration::from_millis(1));
        m.observe("/health/live", 200, Duration::from_millis(1));
        let _guard = InFlight::new(&m);
        let text = m.render(&Gauges { workers: 2, available_workers: 1, ready: true, draining: false, uptime_seconds: 1.5 });
        assert!(text.contains("ipxml_requests_total{route=\"/v1/predict\",status=\"200\"} 2\n"));
        assert!(text.contains("ipxml_requests_total{route=\"/v1/predict\",status=\"400\"} 1\n"));
        assert!(text.contains("ipxml_request_duration_seconds_bucket{route=\"/v1/predict\",le=\"0.005\"} 2\n"));
        assert!(text.contains("ipxml_request_duration_seconds_bucket{route=\"/v1/predict\",le=\"0.05\"} 3\n"));
        assert!(text.contains("ipxml_request_duration_seconds_count{route=\"/v1/predict\"} 3\n"));
        assert!(!text.contains("duration_seconds_count{route=\"/health/live\"}"));
        assert!(text.contains("ipxml_requests_in_flight 1\n"));
        assert!(text.contains("ipxml_streams_active 0\n"));
        assert!(text.contains("ipxml_workers_available 1\n"));
        assert!(text.contains("ipxml_ready 1\n"));
    }
}
