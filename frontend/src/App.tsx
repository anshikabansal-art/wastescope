import { useEffect, useRef, useState } from 'react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import {
  Activity,
  AlertTriangle,
  ShieldCheck,
  Info,
  MapPin,
  Loader2,
  X,
  RefreshCw,
  BarChart2,
  TrendingUp,
  Clock,
  AlertCircle,
  HelpCircle,
  Camera,
  UploadCloud,
  CheckCircle2,
  Sliders,
  Bell,
  Send,
  ShieldAlert,
  FileText,
  CheckCircle,
} from 'lucide-react';

interface WardPrediction {
  ward_id: number;
  ward_name: string;
  geometry: any;
  predicted_probability: number | null;
  has_grievance_data?: boolean;
  is_flagged: boolean;
  score_status?: string;
  reason?: string;
  momentum_pct?: number | null;
  low_baseline?: boolean;
  backlog_trend?: number | null;
}

interface MonthlyHistoryItem {
  year: number;
  month: number;
  period: string;
  garbage_complaints: number;
  total_complaints: number;
  resolution_rate: number | null;
  data_quality_flag: boolean;
  data_quality_note: string | null;
  is_blackspot_next_month_v2: number | null;
  momentum_pct?: number | null;
  low_baseline?: boolean;
  backlog_trend?: number | null;
}

interface ShapFeature {
  feature: string;
  label: string;
  value: number;
  shap_value: number;
  direction: 'up' | 'down';
}

interface ShapExplanationResponse {
  ward_id: number;
  ward_name: string;
  feature_period: string;
  predicted_probability: number | null;
  is_flagged: boolean;
  score_available?: boolean;
  status?: string;
  reason?: string;
  scale?: string;
  scale_note?: string;
  is_low_baseline_sensitive?: boolean;
  baseline_caveat?: string | null;
  top_features: ShapFeature[];
}

interface ApiResponse {
  feature_period?: string;
  forecast_period?: string;
  total_wards?: number;
  wards?: WardPrediction[];
}

interface DetectionItem {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number];
  review_status?: 'accepted' | 'needs_review' | 'rejected';
  review_reason?: string | null;
  veto_class?: string | null;
  veto_conf?: number | null;
}

interface DetectionApiResponse {
  status: string;
  log_id: number;
  filename: string;
  ward_id: number | null;
  conf_threshold: number;
  raw_detection_count: number;
  final_detection_count: number;
  rejected_count?: number;
  detections: DetectionItem[];
}

export default function App() {
  const mapContainer = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);

  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [mapError, setMapError] = useState<string | null>(null);
  const [featurePeriod, setFeaturePeriod] = useState<string>('2024-12');
  const [forecastPeriod, setForecastPeriod] = useState<string>('2025-01');
  const [totalWards, setTotalWards] = useState<number>(0);
  const [flaggedCount, setFlaggedCount] = useState<number>(0);
  const [maxRisk, setMaxRisk] = useState<number>(0);
  const [avgRisk, setAvgRisk] = useState<number>(0);

  const [selectedWard, setSelectedWard] = useState<WardPrediction | null>(null);
  const [wardHistory, setWardHistory] = useState<MonthlyHistoryItem[]>([]);
  const [loadingHistory, setLoadingHistory] = useState<boolean>(false);
  const [activeHoverPoint, setActiveHoverPoint] = useState<MonthlyHistoryItem | null>(null);

  const [explanation, setExplanation] = useState<ShapExplanationResponse | null>(null);
  const [loadingExplanation, setLoadingExplanation] = useState<boolean>(false);

  // YOLO Waste Detection State
  const [showDetectPanel, setShowDetectPanel] = useState<boolean>(false);
  const [activeSideTab, setActiveSideTab] = useState<'ward' | 'yolo'>('ward');
  const [allWardsList, setAllWardsList] = useState<{ ward_id: number; ward_name: string }[]>([]);
  const [detectFile, setDetectFile] = useState<File | null>(null);
  const [detectPreviewUrl, setDetectPreviewUrl] = useState<string | null>(null);
  const [detectWardId, setDetectWardId] = useState<number | ''>('');
  const [detectConfThreshold, setDetectConfThreshold] = useState<number>(0.30);
  const [detectLoading, setDetectLoading] = useState<boolean>(false);
  const [detectError, setDetectError] = useState<string | null>(null);
  const [detectResult, setDetectResult] = useState<DetectionApiResponse | null>(null);
  const [hoveredDetectionIdx, setHoveredDetectionIdx] = useState<number | null>(null);
  const [imageDimensions, setImageDimensions] = useState<{ width: number; height: number }>({ width: 416, height: 416 });
  const fileInputRef = useRef<HTMLInputElement>(null);

  const cachedGeoJson = useRef<GeoJSON.FeatureCollection | null>(null);

  // Boundary Metadata & Validation State
  const [boundaryMeta, setBoundaryMeta] = useState<{
    delimitation_year: number;
    total_wards: number;
    source_file: string;
    version_tag: string;
    description: string;
  } | null>(null);

  const [labelPrecision, setLabelPrecision] = useState<{
    status: string;
    labeled_count: number;
    total_sample: number;
    precision: number | null;
    ci_lower: number | null;
    ci_upper: number | null;
    message?: string;
  } | null>(null);

  const [knownGapsData, setKnownGapsData] = useState<{
    boundary_specification?: any;
    gaps?: Array<{
      id: string;
      title: string;
      severity: string;
      impacted_records: any;
      description: string;
      remediation: string;
    }>;
  } | null>(null);

  const [showWhatItMeasures, setShowWhatItMeasures] = useState<boolean>(false);
  const [showKnownGaps, setShowKnownGaps] = useState<boolean>(false);
  const [wardProfilesMap, setWardProfilesMap] = useState<Record<number, any>>({});
  const [wardProfileMeta, setWardProfileMeta] = useState<{ month?: string; notice?: string } | null>(null);
  const [showClusters, setShowClusters] = useState<boolean>(false);
  const showClustersRef = useRef<boolean>(false);
  const [clustersData, setClustersData] = useState<any>(null);
  const [wardClustersMap, setWardClustersMap] = useState<Record<number, any>>({});
  const [adjustedRankingMeta, setAdjustedRankingMeta] = useState<{ month?: string; total_wards?: number; eligible_count?: number; note?: string } | null>(null);
  const [wardAdjustedMap, setWardAdjustedMap] = useState<Record<number, any>>({});

  // Municipal Advisory Alerts State
  const [showAlertsModal, setShowAlertsModal] = useState<boolean>(false);
  const [alertsConfig, setAlertsConfig] = useState<any>(null);
  const [alertsList, setAlertsList] = useState<any[]>([]);
  const [selectedDigestId, setSelectedDigestId] = useState<number | null>(null);
  const [digestDetail, setDigestDetail] = useState<any>(null);
  const [alertPeriodYear, setAlertPeriodYear] = useState<number>(2026);
  const [alertPeriodMonth, setAlertPeriodMonth] = useState<number>(7);
  const [alertPreview, setAlertPreview] = useState<any>(null);
  const [alertRecipient, setAlertRecipient] = useState<string>('sink-test@wastescope.local');
  const [approverName, setApproverName] = useState<string>('');
  const [alertActionStatus, setAlertActionStatus] = useState<{ text: string; type: 'success' | 'error' | 'info' } | null>(null);
  const [isAlertSubmitting, setIsAlertSubmitting] = useState<boolean>(false);

  const fetchAlertPreview = async (year: number, month: number) => {
    try {
      const res = await fetch(`/api/alerts/preview?year=${year}&month=${month}`);
      if (res.ok) {
        const data = await res.json();
        setAlertPreview(data);
      } else {
        setAlertPreview(null);
      }
    } catch (e) {
      console.warn('Failed to fetch alert preview:', e);
    }
  };

  useEffect(() => {
    if (showAlertsModal) {
      fetchAlertPreview(alertPeriodYear, alertPeriodMonth);
    }
  }, [showAlertsModal, alertPeriodYear, alertPeriodMonth]);

  const fetchAlertsConfig = async () => {
    try {
      const res = await fetch('/api/alerts/config');
      if (res.ok) {
        const data = await res.json();
        setAlertsConfig(data);
      }
    } catch (e) {
      console.warn('Failed to fetch alerts configuration:', e);
    }
  };

  const fetchAlertsList = async () => {
    try {
      const res = await fetch('/api/alerts/digests');
      if (res.ok) {
        const data = await res.json();
        setAlertsList(data.digests || []);
        if (data.digests && data.digests.length > 0 && !selectedDigestId) {
          fetchDigestDetail(data.digests[0].id);
        }
      }
    } catch (e) {
      console.warn('Failed to fetch alerts digests list:', e);
    }
  };

  const fetchDigestDetail = async (id: number) => {
    try {
      setSelectedDigestId(id);
      const res = await fetch(`/api/alerts/digests/${id}`);
      if (res.ok) {
        const data = await res.json();
        setDigestDetail(data);
      }
    } catch (e) {
      console.warn(`Failed to fetch digest detail for #${id}:`, e);
    }
  };

  const handleGenerateDigest = async () => {
    if (!alertRecipient.trim()) {
      setAlertActionStatus({ text: 'Recipient address is required.', type: 'error' });
      return;
    }
    setIsAlertSubmitting(true);
    setAlertActionStatus(null);
    try {
      const res = await fetch('/api/alerts/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          year: alertPeriodYear,
          month: alertPeriodMonth,
          recipient: alertRecipient.trim()
        })
      });
      const data = await res.json();
      if (!res.ok) {
        setAlertActionStatus({ text: data.detail || 'Failed to generate digest.', type: 'error' });
      } else if (data.status === 'no_alert' || data.has_alert === false) {
        setAlertActionStatus({ text: data.message || `No alert this month (${alertPeriodYear}-${alertPeriodMonth.toString().padStart(2, '0')}).`, type: 'info' });
      } else {
        setAlertActionStatus({ text: `Digest ${data.alert_reference} generated successfully in Draft status.`, type: 'success' });
        await fetchAlertsList();
        if (data.digest_id) {
          await fetchDigestDetail(data.digest_id);
        }
      }
    } catch (e: any) {
      setAlertActionStatus({ text: e.message || 'Error generating digest.', type: 'error' });
    } finally {
      setIsAlertSubmitting(false);
    }
  };

  const handleApproveDigest = async (id: number) => {
    if (!approverName.trim()) {
      setAlertActionStatus({ text: 'Reviewer name / identifier is required for human approval.', type: 'error' });
      return;
    }
    setIsAlertSubmitting(true);
    setAlertActionStatus(null);
    try {
      const res = await fetch(`/api/alerts/digests/${id}/approve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          approved_by: approverName.trim()
        })
      });
      const data = await res.json();
      if (!res.ok) {
        setAlertActionStatus({ text: data.detail || 'Approval failed.', type: 'error' });
      } else {
        setAlertActionStatus({ text: `Human approval recorded by ${approverName.trim()}. Ready for dispatch.`, type: 'success' });
        await fetchAlertsList();
        await fetchDigestDetail(id);
      }
    } catch (e: any) {
      setAlertActionStatus({ text: e.message || 'Error recording approval.', type: 'error' });
    } finally {
      setIsAlertSubmitting(false);
    }
  };

  const handleDispatchDigest = async (id: number) => {
    setIsAlertSubmitting(true);
    setAlertActionStatus(null);
    try {
      const res = await fetch(`/api/alerts/digests/${id}/dispatch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          actor: approverName.trim() || 'dashboard_operator'
        })
      });
      const data = await res.json();
      if (!res.ok) {
        setAlertActionStatus({ text: data.detail || 'Dispatch rejected.', type: 'error' });
      } else {
        setAlertActionStatus({
          text: `Submission result: ${data.provider_response || data.current_status}`,
          type: data.status === 'success' ? 'success' : 'error'
        });
      }
      await fetchAlertsList();
      await fetchDigestDetail(id);
    } catch (e: any) {
      setAlertActionStatus({ text: e.message || 'Error during dispatch.', type: 'error' });
    } finally {
      setIsAlertSubmitting(false);
    }
  };

  const fetchMetadata = async () => {
    try {
      const [bRes, lpRes, kgRes, profRes, clRes, adjRes] = await Promise.all([
        fetch('/api/metadata/boundary').then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetch('/api/validation/label-precision').then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetch('/api/metadata/known-gaps').then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetch('/api/wards/profile').then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetch('/api/wards/clusters').then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetch('/api/wards/adjusted-ranking').then((r) => (r.ok ? r.json() : null)).catch(() => null),
      ]);
      if (bRes) setBoundaryMeta(bRes);
      if (lpRes) setLabelPrecision(lpRes);
      if (kgRes) setKnownGapsData(kgRes);
      if (profRes && Array.isArray(profRes.wards)) {
        const pmap: Record<number, any> = {};
        for (const w of profRes.wards) {
          pmap[w.ward_id] = w;
        }
        setWardProfilesMap(pmap);
        setWardProfileMeta({ month: profRes.month, notice: profRes.notice });
      }
      if (clRes && Array.isArray(clRes.wards)) {
        const cmap: Record<number, any> = {};
        for (const w of clRes.wards) {
          cmap[w.ward_id] = w;
        }
        setClustersData(clRes);
        setWardClustersMap(cmap);
      }
      if (adjRes && Array.isArray(adjRes.wards)) {
        const amap: Record<number, any> = {};
        for (const w of adjRes.wards) {
          amap[w.ward_id] = w;
        }
        setAdjustedRankingMeta({
          month: adjRes.month,
          total_wards: adjRes.total_wards,
          eligible_count: adjRes.eligible_count,
          note: adjRes.note,
        });
        setWardAdjustedMap(amap);
      }
    } catch (e) {
      console.warn('Failed to load auxiliary metadata:', e);
    }
  };

  const fetchRiskData = async () => {
    try {
      setLoading(true);
      setError(null);

      const response = await fetch('/api/wards/risk').catch(() => fetch('http://localhost:8000/api/wards/risk'));

      if (!response.ok) {
        throw new Error(`API error HTTP ${response.status}`);
      }

      const data: ApiResponse | WardPrediction[] = await response.json();

      let wardsList: WardPrediction[] = [];
      let fPeriod = '2024-12';
      let fcPeriod = '2025-01';

      if (Array.isArray(data)) {
        wardsList = data;
        fPeriod = response.headers.get('X-Feature-Period') || '2024-12';
        fcPeriod = response.headers.get('X-Forecast-Period') || '2025-01';
      } else {
        wardsList = data.wards || [];
        fPeriod = data.feature_period || '2024-12';
        fcPeriod = data.forecast_period || '2025-01';
      }

      setFeaturePeriod(fPeriod);
      setForecastPeriod(fcPeriod);
      setTotalWards(wardsList.length);

      // Populate sorted wards list for detector dropdown
      const sortedWards = [...wardsList]
        .map((w) => ({ ward_id: w.ward_id, ward_name: w.ward_name }))
        .sort((a, b) => a.ward_id - b.ward_id);
      setAllWardsList(sortedWards);

      const validWards = wardsList.filter((w) => w.has_grievance_data !== false && w.predicted_probability != null);
      const flagged = validWards.filter((w) => w.is_flagged);
      setFlaggedCount(flagged.length);

      const probs = validWards.map((w) => w.predicted_probability as number);
      if (probs.length > 0) {
        setMaxRisk(Math.max(...probs));
        setAvgRisk(probs.reduce((a, b) => a + b, 0) / probs.length);
      }

      // Build GeoJSON FeatureCollection
      const geojson: GeoJSON.FeatureCollection = {
        type: 'FeatureCollection',
        features: wardsList.map((ward) => ({
          type: 'Feature',
          geometry: ward.geometry,
          properties: {
            ward_id: ward.ward_id,
            ward_name: ward.ward_name,
            predicted_probability: ward.predicted_probability,
            has_grievance_data: ward.has_grievance_data !== false,
            is_flagged: ward.is_flagged,
            momentum_pct: ward.momentum_pct,
            low_baseline: ward.low_baseline,
            backlog_trend: ward.backlog_trend,
            cluster_type: wardClustersMap[ward.ward_id]?.cluster_type || 'not significant',
          },
        })),
      };

      cachedGeoJson.current = geojson;

      if (map.current && map.current.isStyleLoaded()) {
        const source = map.current.getSource('wards') as maplibregl.GeoJSONSource;
        if (source) {
          source.setData(geojson);
        } else {
          setupMapLayers(geojson);
        }
      }
    } catch (err: any) {
      console.error('Error fetching risk data:', err);
      setError(err.message || 'Failed to load risk prediction data');
    } finally {
      setLoading(false);
    }
  };

  const fetchWardHistory = async (wardId: number) => {
    try {
      setLoadingHistory(true);
      const res = await fetch(`/api/wards/${wardId}/history`).catch(() =>
        fetch(`http://localhost:8000/api/wards/${wardId}/history`)
      );
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      setWardHistory(data.history || []);
    } catch (e) {
      console.warn(`Failed to fetch history for ward ${wardId}:`, e);
      setWardHistory([]);
    } finally {
      setLoadingHistory(false);
    }
  };

  const fetchWardExplanation = async (wardId: number) => {
    try {
      setLoadingExplanation(true);
      const res = await fetch(`/api/wards/${wardId}/explain`).catch(() =>
        fetch(`http://localhost:8000/api/wards/${wardId}/explain`)
      );
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data: ShapExplanationResponse = await res.json();
      setExplanation(data);
    } catch (e) {
      console.warn(`Failed to fetch SHAP explanation for ward ${wardId}:`, e);
      setExplanation(null);
    } finally {
      setLoadingExplanation(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setDetectFile(file);
      setDetectResult(null);
      setDetectError(null);
      if (detectPreviewUrl) {
        URL.revokeObjectURL(detectPreviewUrl);
      }
      setDetectPreviewUrl(URL.createObjectURL(file));
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      if (file.type.startsWith('image/')) {
        setDetectFile(file);
        setDetectResult(null);
        setDetectError(null);
        if (detectPreviewUrl) {
          URL.revokeObjectURL(detectPreviewUrl);
        }
        setDetectPreviewUrl(URL.createObjectURL(file));
      } else {
        setDetectError('Please drop an image file (JPEG, PNG, WEBP, etc.)');
      }
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
  };

  const handleResetImage = () => {
    setDetectFile(null);
    if (detectPreviewUrl) {
      URL.revokeObjectURL(detectPreviewUrl);
    }
    setDetectPreviewUrl(null);
    setDetectResult(null);
    setDetectError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleRunDetection = async () => {
    if (!detectFile) {
      setDetectError('Please select or upload an image first.');
      return;
    }

    try {
      setDetectLoading(true);
      setDetectError(null);

      const formData = new FormData();
      formData.append('file', detectFile);
      if (detectWardId !== '') {
        formData.append('ward_id', detectWardId.toString());
      }
      formData.append('conf_threshold', detectConfThreshold.toString());

      let response: Response;
      try {
        response = await fetch('/api/detect', {
          method: 'POST',
          body: formData,
        });
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
      } catch {
        response = await fetch('http://localhost:8000/api/detect', {
          method: 'POST',
          body: formData,
        });
      }

      if (!response.ok) {
        const errText = await response.text().catch(() => '');
        throw new Error(`Detection failed (HTTP ${response.status}): ${errText}`);
      }

      const result: DetectionApiResponse = await response.json();
      setDetectResult(result);
    } catch (err: any) {
      console.error('Detection error:', err);
      setDetectError(err.message || 'Failed to complete waste detection');
    } finally {
      setDetectLoading(false);
    }
  };

  const getScoreFillPaint = (): any => [
    'case',
    ['==', ['get', 'has_grievance_data'], false],
    '#475569',
    [
      'interpolate',
      ['linear'],
      ['coalesce', ['get', 'predicted_probability'], 0.0],
      0.0, '#fef0d9',
      0.15, '#fdcc8a',
      0.30, '#fc8d59',
      0.50, '#e34a33',
      0.75, '#b30000',
      1.0, '#7f0000',
    ],
  ];

  const getClusterFillPaint = (): any => [
    'match',
    ['coalesce', ['get', 'cluster_type'], 'not significant'],
    'high-high', '#e11d48',
    'low-low', '#2563eb',
    'high-low', '#f59e0b',
    'low-high', '#06b6d4',
    '#475569',
  ];

  const setupMapLayers = (geojson: GeoJSON.FeatureCollection) => {
    if (!map.current) return;

    try {
      if (!map.current.getSource('wards')) {
        map.current.addSource('wards', {
          type: 'geojson',
          data: geojson,
        });
      }

      if (!map.current.getLayer('wards-fill')) {
        map.current.addLayer({
          id: 'wards-fill',
          type: 'fill',
          source: 'wards',
          paint: {
            'fill-color': showClustersRef.current ? getClusterFillPaint() : getScoreFillPaint(),
            'fill-opacity': 0.75,
          },
        });
      }

      if (!map.current.getLayer('wards-borders')) {
        map.current.addLayer({
          id: 'wards-borders',
          type: 'line',
          source: 'wards',
          paint: {
            'line-color': '#1e293b',
            'line-width': 1,
            'line-opacity': 0.8,
          },
        });
      }

      if (!map.current.getLayer('wards-flagged-border')) {
        map.current.addLayer({
          id: 'wards-flagged-border',
          type: 'line',
          source: 'wards',
          filter: ['==', ['get', 'is_flagged'], true],
          paint: {
            'line-color': '#450a0a',
            'line-width': 2.5,
            'line-opacity': 1.0,
          },
        });
      }

      if (!map.current.getLayer('wards-highlight')) {
        map.current.addLayer({
          id: 'wards-highlight',
          type: 'line',
          source: 'wards',
          filter: ['==', ['get', 'ward_id'], -1],
          paint: {
            'line-color': '#38bdf8',
            'line-width': 3.5,
            'line-opacity': 1.0,
          },
        });
      }

      map.current.on('mouseenter', 'wards-fill', () => {
        if (map.current) map.current.getCanvas().style.cursor = 'pointer';
      });

      map.current.on('mouseleave', 'wards-fill', () => {
        if (map.current) map.current.getCanvas().style.cursor = '';
      });

      map.current.on('click', 'wards-fill', (e) => {
        if (!e.features || e.features.length === 0) return;
        const feature = e.features[0];
        const props = feature.properties as any;

        const wardObj: WardPrediction = {
          ward_id: Number(props.ward_id),
          ward_name: props.ward_name,
          geometry: feature.geometry,
          predicted_probability: props.predicted_probability !== undefined && props.predicted_probability !== null ? Number(props.predicted_probability) : null,
          has_grievance_data: props.has_grievance_data !== undefined ? Boolean(props.has_grievance_data) : true,
          is_flagged: Boolean(props.is_flagged),
          momentum_pct: props.momentum_pct !== undefined && props.momentum_pct !== null ? Number(props.momentum_pct) : null,
          low_baseline: Boolean(props.low_baseline),
          backlog_trend: props.backlog_trend !== undefined && props.backlog_trend !== null ? Number(props.backlog_trend) : null,
        };

        setSelectedWard(wardObj);
        setActiveSideTab('ward');
        fetchWardHistory(props.ward_id);
        fetchWardExplanation(props.ward_id);

        if (map.current && map.current.getLayer('wards-highlight')) {
          map.current.setFilter('wards-highlight', ['==', ['get', 'ward_id'], props.ward_id]);
        }
      });
    } catch (layerErr) {
      console.warn('Error attaching map layers:', layerErr);
    }
  };

  useEffect(() => {
    showClustersRef.current = showClusters;
    if (cachedGeoJson.current && Object.keys(wardClustersMap).length > 0) {
      cachedGeoJson.current = {
        ...cachedGeoJson.current,
        features: cachedGeoJson.current.features.map((feat: any) => ({
          ...feat,
          properties: {
            ...feat.properties,
            cluster_type: wardClustersMap[feat.properties?.ward_id]?.cluster_type || 'not significant',
          },
        })),
      };
      if (map.current && map.current.isStyleLoaded()) {
        const src = map.current.getSource('wards') as maplibregl.GeoJSONSource | undefined;
        if (src) src.setData(cachedGeoJson.current);
      }
    }
    if (map.current && map.current.getLayer('wards-fill')) {
      map.current.setPaintProperty(
        'wards-fill',
        'fill-color',
        showClusters ? getClusterFillPaint() : getScoreFillPaint()
      );
    }
    if (map.current && map.current.getLayer('wards-flagged-border')) {
      map.current.setLayoutProperty(
        'wards-flagged-border',
        'visibility',
        showClusters ? 'none' : 'visible'
      );
    }
  }, [showClusters, wardClustersMap]);

  useEffect(() => {
    (window as any).selectWardById = (targetWardId: number) => {
      const feat = cachedGeoJson.current?.features?.find((f: any) => f.properties?.ward_id === targetWardId);
      if (feat && feat.properties) {
        const props = feat.properties as any;
        const wardObj: WardPrediction = {
          ward_id: Number(props.ward_id),
          ward_name: props.ward_name,
          geometry: feat.geometry,
          predicted_probability: props.predicted_probability !== undefined && props.predicted_probability !== null ? Number(props.predicted_probability) : null,
          has_grievance_data: props.has_grievance_data !== undefined ? Boolean(props.has_grievance_data) : true,
          is_flagged: Boolean(props.is_flagged),
          momentum_pct: props.momentum_pct !== undefined && props.momentum_pct !== null ? Number(props.momentum_pct) : null,
          low_baseline: Boolean(props.low_baseline),
          backlog_trend: props.backlog_trend !== undefined && props.backlog_trend !== null ? Number(props.backlog_trend) : null,
        };
        setSelectedWard(wardObj);
        setActiveSideTab('ward');
        fetchWardHistory(targetWardId);
        fetchWardExplanation(targetWardId);
        if (map.current && map.current.getLayer('wards-highlight')) {
          map.current.setFilter('wards-highlight', ['==', ['get', 'ward_id'], targetWardId]);
        }
      }
    };

    fetchRiskData();
    fetchMetadata();

    if (map.current || !mapContainer.current) return;

    const fallbackMsg = 'Map could not load - your browser or graphics driver may not support the required WebGL rendering. Try updating your browser, or check chrome://gpu for hardware acceleration status.';

    const isWebGLSupported = (): boolean => {
      try {
        const canvas = document.createElement('canvas');
        const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
        if (!gl) return false;
        if (typeof (maplibregl as any).supported === 'function') {
          return (maplibregl as any).supported();
        }
        return true;
      } catch (e) {
        return false;
      }
    };

    if (!isWebGLSupported()) {
      console.warn('WebGL is not supported in this browser environment.');
      setMapError(fallbackMsg);
      return;
    }

    const darkFallbackStyle: maplibregl.StyleSpecification = {
      version: 8,
      name: 'Dark Fallback',
      sources: {},
      layers: [
        {
          id: 'background',
          type: 'background',
          paint: {
            'background-color': '#090d16',
          },
        },
      ],
    };

    try {
      map.current = new maplibregl.Map({
        container: mapContainer.current,
        style: 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
        center: [77.5946, 12.9716],
        zoom: 11,
      });

      map.current.on('error', (e) => {
        if (e && e.error && e.error.message && e.error.message.includes('WebGL')) {
          setMapError(fallbackMsg);
        }
      });

      map.current.on('load', () => {
        if (cachedGeoJson.current) {
          setupMapLayers(cachedGeoJson.current);
        }
      });
    } catch (err: any) {
      console.warn('Map initialization caught error, applying fallback:', err);
      try {
        map.current = new maplibregl.Map({
          container: mapContainer.current,
          style: darkFallbackStyle,
          center: [77.5946, 12.9716],
          zoom: 11,
        });
        map.current.on('load', () => {
          if (cachedGeoJson.current) {
            setupMapLayers(cachedGeoJson.current);
          }
        });
      } catch (fatalErr: any) {
        setMapError(fallbackMsg);
      }
    }

    return () => {
      if (map.current) {
        map.current.remove();
        map.current = null;
      }
    };
  }, []);

  const hasDataQualityAnomalies = wardHistory.some((h) => h.data_quality_flag);

  return (
    <div className="relative w-screen h-screen overflow-hidden font-sans bg-slate-950 text-slate-100">
      {/* Full-screen Map Canvas */}
      <div ref={mapContainer} className="absolute inset-0 w-full h-full" />

      {/* Visible Map Fallback Message Overlay when WebGL / MapLibre initialization fails */}
      {mapError && (
        <div className="absolute inset-0 z-50 flex items-center justify-center bg-slate-950/95 p-6 text-center">
          <div className="max-w-md p-6 bg-slate-900/90 backdrop-blur-md border border-rose-500/40 rounded-2xl shadow-2xl space-y-4">
            <div className="flex justify-center">
              <div className="p-3 bg-rose-500/10 rounded-full border border-rose-500/20 text-rose-400">
                <AlertTriangle className="w-8 h-8 text-rose-400" />
              </div>
            </div>
            <h2 className="text-lg font-bold text-slate-100">Map Rendering Failed</h2>
            <p className="text-xs text-rose-200/90 leading-relaxed bg-rose-950/40 p-3 rounded-lg border border-rose-900/50 text-left font-mono">
              {mapError}
            </p>
          </div>
        </div>
      )}

      {/* Top Header Card */}
      <header className="absolute top-4 left-4 z-10 bg-slate-900/90 backdrop-blur-md text-white p-4 rounded-xl shadow-2xl border border-slate-700/60 max-w-md w-full">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center space-x-2">
            <Activity className="w-6 h-6 text-emerald-400 animate-pulse" />
            <div>
              <h1 className="text-xl font-bold tracking-tight">WasteScope</h1>
              <p className="text-xs text-slate-400">Civic Complaint Surge & Overflow Risk Forecasting</p>
            </div>
          </div>
          <div className="flex items-center space-x-1.5">
            <button
              id="btn-what-this-measures"
              onClick={() => setShowWhatItMeasures(true)}
              title="What this measures & analytical limitations"
              className="flex items-center space-x-1 px-2 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-sky-300 border border-slate-700 transition-colors"
            >
              <HelpCircle className="w-3.5 h-3.5 text-sky-400" />
              <span className="hidden sm:inline">Scope</span>
            </button>
            <button
              id="btn-known-gaps"
              onClick={() => setShowKnownGaps(true)}
              title="Known Gaps & Delimitation Discrepancies"
              className="flex items-center space-x-1 px-2 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-amber-300 border border-slate-700 transition-colors"
            >
              <AlertCircle className="w-3.5 h-3.5 text-amber-400" />
              <span className="hidden sm:inline">Gaps ({knownGapsData?.gaps?.length ?? 5})</span>
            </button>
            <button
              id="btn-municipal-alerts"
              onClick={() => {
                setShowAlertsModal(true);
                fetchAlertsConfig();
                fetchAlertsList();
              }}
              title="Municipal Advisory Alerts & Verification"
              className={`flex items-center space-x-1 px-2 py-1.5 rounded-lg text-xs font-semibold border transition-all ${showAlertsModal
                  ? 'bg-amber-500/20 text-amber-300 border-amber-500/50 shadow-sm'
                  : 'bg-slate-800 hover:bg-slate-700 text-amber-300 border-slate-700'
                }`}
            >
              <Bell className="w-3.5 h-3.5 text-amber-400" />
              <span className="hidden sm:inline">Alerts</span>
            </button>
            <button
              id="toggle-yolo-btn"
              onClick={() => {
                setShowDetectPanel((prev) => {
                  const nextState = !prev;
                  if (nextState) {
                    setActiveSideTab('yolo');
                  }
                  return nextState;
                });
              }}
              title="Toggle YOLO Waste Detection"
              className={`flex items-center space-x-1 px-2 py-1.5 rounded-lg text-xs font-semibold border transition-all ${showDetectPanel
                  ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/50 shadow-sm'
                  : 'bg-slate-800 hover:bg-slate-700 text-slate-300 border-slate-700'
                }`}
            >
              <Camera className="w-3.5 h-3.5 text-emerald-400" />
              <span className="hidden sm:inline">YOLO</span>
            </button>
            <button
              onClick={() => {
                fetchRiskData();
                fetchMetadata();
              }}
              title="Refresh Risk Predictions"
              className="p-1.5 bg-slate-800 hover:bg-slate-700 rounded-lg text-slate-300 transition-colors border border-slate-700"
            >
              <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin text-amber-400' : ''}`} />
            </button>
          </div>
        </div>

        {/* Dynamic Forecast Caption Banner */}
        <div className="mt-2.5 bg-slate-950/80 p-2.5 rounded-lg border border-slate-800 text-xs text-slate-300 leading-relaxed space-y-1.5">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-1.5 font-semibold text-amber-400">
              <Info className="w-4 h-4 flex-shrink-0 text-amber-400" />
              <span>Forecast: {forecastPeriod} (Next Month)</span>
            </div>
            <span className="text-[10px] font-mono text-emerald-400 bg-emerald-950/60 px-1.5 py-0.5 rounded border border-emerald-800/60">
              Feature: {featurePeriod}
            </span>
          </div>
          <p className="text-[11px] text-slate-400 leading-snug">
            Citizen complaint surge risk modeled with <span className="font-mono text-emerald-300">XGBoost</span> over civic grievances & spatial covariates.
          </p>
          <p className="text-[11px] text-slate-400 leading-snug">
            Original model forecast (weather data to Dec 2024). Recent months to Jul 2026: see Alerts, ward profile and clusters.
          </p>

          {/* Boundary Delimitation & Source Specification */}
          <div className="pt-1.5 border-t border-slate-800/80 flex items-center justify-between text-[10px] font-mono text-slate-400">
            <span className="flex items-center space-x-1">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
              <span>Boundary: <span className="text-slate-200">BBMP 198-Ward ({boundaryMeta?.delimitation_year ?? 2015})</span></span>
            </span>
            <span className="text-slate-500 truncate max-w-[130px]">{boundaryMeta?.source_file ?? 'bbmp_198_wards_2015.kml'}</span>
          </div>

          {/* Grievance Label Precision Status Badge */}
          <div className="flex items-center justify-between text-[10px] font-mono px-2 py-1 rounded bg-slate-900/90 border border-slate-800">
            <span className="text-slate-300">Label Precision:</span>
            <span
              id="label-precision-badge"
              className={`px-1.5 py-0.5 rounded font-semibold ${labelPrecision?.status === 'completed' && labelPrecision.precision
                  ? 'bg-emerald-950/60 text-emerald-300 border border-emerald-700/50'
                  : 'bg-amber-950/60 text-amber-300 border border-amber-700/50'
                }`}
            >
              {labelPrecision?.status === 'completed' && labelPrecision.precision
                ? `${(labelPrecision.precision * 100).toFixed(1)}%`
                : 'PENDING (0/200 annotated)'}
            </span>
          </div>
        </div>

        {/* Quick Summary Stats Grid */}
        <div className="grid grid-cols-4 gap-1.5 mt-3 pt-3 border-t border-slate-800/80 text-center">
          <div className="bg-slate-800/50 p-2 rounded-lg border border-slate-700/50">
            <div className="text-[9px] uppercase font-bold text-slate-400 tracking-wider">Total Wards</div>
            <div className="text-sm font-extrabold text-white">{loading ? '...' : totalWards}</div>
          </div>
          <div className="bg-rose-950/40 p-2 rounded-lg border border-rose-800/50">
            <div className="text-[9px] uppercase font-bold text-rose-300 tracking-wider">High Risk</div>
            <div className="text-sm font-extrabold text-rose-400">{loading ? '...' : flaggedCount}</div>
          </div>
          <div className="bg-slate-800/50 p-2 rounded-lg border border-slate-700/50">
            <div className="text-[9px] uppercase font-bold text-slate-400 tracking-wider">Max Score</div>
            <div className="text-sm font-extrabold text-amber-400">
              {loading ? '...' : maxRisk.toFixed(3)}
            </div>
          </div>
          <div className="bg-slate-800/50 p-2 rounded-lg border border-slate-700/50">
            <div className="text-[9px] uppercase font-bold text-slate-400 tracking-wider">Avg Score</div>
            <div className="text-sm font-extrabold text-emerald-400">
              {loading ? '...' : avgRisk.toFixed(3)}
            </div>
          </div>
        </div>

        {error && (
          <div className="mt-3 p-2 bg-rose-950/80 border border-rose-800 rounded-lg text-rose-300 text-xs flex items-center space-x-2">
            <AlertTriangle className="w-4 h-4 flex-shrink-0 text-rose-400" />
            <span>{error}</span>
          </div>
        )}
      </header>

      {/* "What this measures" Modal */}
      {showWhatItMeasures && (
        <div id="what-this-measures-modal" className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4">
          <div className="bg-slate-900 border border-slate-700/80 rounded-2xl shadow-2xl max-w-2xl w-full p-6 text-white max-h-[90vh] overflow-y-auto space-y-4 animate-in fade-in zoom-in-95 duration-150">
            <div className="flex items-start justify-between pb-3 border-b border-slate-800">
              <div className="flex items-center space-x-2">
                <div className="p-2 rounded-lg bg-sky-500/10 border border-sky-500/20 text-sky-400">
                  <HelpCircle className="w-5 h-5" />
                </div>
                <div>
                  <h2 className="text-lg font-bold text-white">What This Measures</h2>
                  <p className="text-xs text-slate-400">System Definition, Data Boundaries & Analytical Limitations</p>
                </div>
              </div>
              <button
                id="close-measures-modal-btn"
                onClick={() => setShowWhatItMeasures(false)}
                className="p-1 text-slate-400 hover:text-white bg-slate-800 hover:bg-slate-700 rounded-lg transition-colors"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Core Definition */}
            <div className="bg-slate-950/70 p-4 rounded-xl border border-slate-800 text-xs text-slate-300 space-y-2">
              <div className="font-semibold text-sky-400 flex items-center space-x-1.5">
                <Info className="w-4 h-4" />
                <span>Primary Signal: Citizen Complaints (Not Verified Physical Waste)</span>
              </div>
              <p className="leading-relaxed">
                WasteScope forecasts the <strong>statistical surge risk of citizen-submitted civic complaints</strong> filed through the BBMP Sahaaya grievance system. It combines historical complaint volume with urban spatial features (population density, commercial POI density, waste facility access, road network density, satellite NDVI green cover, and daily meteorological rainfall/temperature).
              </p>
              <div className="p-2 rounded bg-amber-950/30 border border-amber-800/40 text-amber-200/90 text-[11px] leading-relaxed">
                <strong>Crucial Distinction:</strong> Predictions model <em>citizen reporting intensity and municipal operational strain</em>, NOT automated continuous camera surveillance or certified ground-truth garbage tonnage.
              </div>
            </div>

            {/* Analytical Limitations */}
            <div className="space-y-2.5">
              <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider font-mono">Key Limitations & Caveats</h3>

              {/* Limitation 1: Oct 2024 */}
              <div className="p-3 rounded-lg bg-slate-800/50 border border-slate-700/50 space-y-1 text-xs">
                <div className="flex items-center space-x-1.5 font-semibold text-amber-400">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400 flex-shrink-0" />
                  <span>1. October 2024 Administrative Surge Anomaly</span>
                </div>
                <p className="text-slate-400 leading-relaxed text-[11px]">
                  October 2024 data exhibits a synchronized citywide surge in complaint filings and closures. Cause not established (unverified hypothesis: see GAP-04). Lag and rolling average features for Q4 2024 reflect this operational shift.
                </p>
              </div>

              {/* Limitation 2: Low-volume wards */}
              <div className="p-3 rounded-lg bg-slate-800/50 border border-slate-700/50 space-y-1 text-xs">
                <div className="flex items-center space-x-1.5 font-semibold text-amber-400">
                  <Sliders className="w-3.5 h-3.5 text-amber-400 flex-shrink-0" />
                  <span>2. Target Sensitivity in Low-Volume Wards (&le; 15 complaints/month)</span>
                </div>
                <p className="text-slate-400 leading-relaxed text-[11px]">
                  Wards with very low baseline complaint volume (&le; 15/month) can trigger relative-surge criteria (&ge; 1.5&times; baseline) with just 5 to 8 incremental complaints. The inspector badges these wards with an analytical caveat.
                </p>
              </div>

              {/* Limitation 3: Zero-complaint wards */}
              <div className="p-3 rounded-lg bg-slate-800/50 border border-slate-700/50 space-y-1 text-xs">
                <div className="flex items-center space-x-1.5 font-semibold text-rose-400">
                  <AlertCircle className="w-3.5 h-3.5 text-rose-400 flex-shrink-0" />
                  <span>3. Zero-Complaint Wards Do Not Prove Absence of Waste</span>
                </div>
                <p className="text-slate-400 leading-relaxed text-[11px]">
                  Zero-complaint wards represent no complaints recorded (reflecting lack of citizen reporting or app adoption), NOT verified absence of accumulated solid waste.
                </p>
              </div>
            </div>

            {/* Boundary Specification */}
            <div className="p-3 rounded-lg bg-slate-950/80 border border-slate-800 text-[11px] text-slate-400 flex items-center justify-between font-mono">
              <div>
                <span className="text-slate-200 font-semibold">Boundary Standard:</span> BBMP 198-Ward Delimitation ({boundaryMeta?.delimitation_year ?? 2015})
              </div>
              <div className="text-slate-500">
                Source: {boundaryMeta?.source_file ?? 'bbmp_198_wards_2015.kml'}
              </div>
            </div>

            <div className="pt-2 flex justify-end">
              <button
                id="btn-close-measures-modal"
                onClick={() => setShowWhatItMeasures(false)}
                className="px-4 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg border border-slate-700 transition-colors"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      {/* "Known Gaps" Modal */}
      {showKnownGaps && (
        <div id="known-gaps-modal" className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4">
          <div className="bg-slate-900 border border-slate-700/80 rounded-2xl shadow-2xl max-w-2xl w-full p-6 text-white max-h-[90vh] overflow-y-auto space-y-4 animate-in fade-in zoom-in-95 duration-150">
            <div className="flex items-start justify-between pb-3 border-b border-slate-800">
              <div className="flex items-center space-x-2">
                <div className="p-2 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-400">
                  <AlertCircle className="w-5 h-5" />
                </div>
                <div>
                  <h2 className="text-lg font-bold text-white">Known System Gaps & Boundaries</h2>
                  <p className="text-xs text-slate-400">Documented Discrepancies, Delimitation Shifts & Evaluation State</p>
                </div>
              </div>
              <button
                id="close-gaps-modal-btn"
                onClick={() => setShowKnownGaps(false)}
                className="p-1 text-slate-400 hover:text-white bg-slate-800 hover:bg-slate-700 rounded-lg transition-colors"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Gaps List */}
            <div className="space-y-3">
              {(knownGapsData?.gaps || []).map((gap: any) => (
                <div key={gap.id} className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800 text-xs space-y-1.5">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <span className="font-mono font-bold text-amber-400">{gap.id}</span>
                      <span className="font-semibold text-slate-200">{gap.title}</span>
                    </div>
                    <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${gap.severity === 'High'
                        ? 'bg-rose-950/80 text-rose-300 border border-rose-800'
                        : gap.severity === 'Medium'
                          ? 'bg-amber-950/80 text-amber-300 border border-amber-800'
                          : 'bg-slate-800 text-slate-300 border border-slate-700'
                      }`}>
                      {gap.severity}
                    </span>
                  </div>
                  <p className="text-slate-400 leading-relaxed text-[11px]">{gap.description}</p>
                  <div className="pt-1 text-[10px] font-mono text-emerald-400/90 flex items-start space-x-1">
                    <span className="text-slate-500">Remediation:</span>
                    <span>{gap.remediation}</span>
                  </div>
                  {gap.known_fragility && (
                    <div className="pt-1 text-[10px] font-mono text-amber-300/90 flex items-start space-x-1 bg-amber-950/30 p-2 rounded border border-amber-900/40 mt-1">
                      <span className="text-amber-400 font-semibold flex-shrink-0">Fragility Margin:</span>
                      <span className="text-amber-200/90">{gap.known_fragility}</span>
                    </div>
                  )}
                </div>
              ))}
            </div>

            <div className="pt-2 flex justify-end">
              <button
                id="btn-close-gaps-modal"
                onClick={() => setShowKnownGaps(false)}
                className="px-4 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg border border-slate-700 transition-colors"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Municipal Advisory Alerts Modal */}
      {showAlertsModal && (
        <div id="municipal-alerts-modal" className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4">
          <div className="bg-slate-900 border border-slate-700/80 rounded-2xl shadow-2xl max-w-4xl w-full p-6 text-white max-h-[92vh] overflow-y-auto space-y-4 animate-in fade-in zoom-in-95 duration-150">
            {/* Modal Header */}
            <div className="flex items-start justify-between pb-3 border-b border-slate-800">
              <div className="flex items-center space-x-2.5">
                <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/20 text-amber-400">
                  <Bell className="w-5 h-5" />
                </div>
                <div>
                  <h2 className="text-lg font-bold text-white flex items-center space-x-2">
                    <span>Municipal Advisory Alerts & Notification Pathway</span>
                    <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
                      Approval-Gated
                    </span>
                  </h2>
                  <p className="text-xs text-slate-400">
                    Real, approval-gated advisory alerts to Bengaluru civic authorities with complete audit logging
                  </p>
                </div>
              </div>
              <button
                id="close-alerts-modal-btn"
                onClick={() => setShowAlertsModal(false)}
                className="p-1 text-slate-400 hover:text-white bg-slate-800 hover:bg-slate-700 rounded-lg transition-colors"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Live Channel Connection Status Banner */}
            <div className={`p-4 rounded-xl border text-xs space-y-1.5 ${alertsConfig?.is_configured
                ? 'bg-emerald-950/30 border-emerald-800/60'
                : 'bg-amber-950/25 border-amber-800/50'
              }`}>
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-2">
                  {alertsConfig?.is_configured ? (
                    <CheckCircle className="w-4 h-4 text-emerald-400 flex-shrink-0" />
                  ) : (
                    <ShieldAlert className="w-4 h-4 text-amber-400 flex-shrink-0" />
                  )}
                  <span className={`font-bold ${alertsConfig?.is_configured ? 'text-emerald-300' : 'text-amber-300'}`}>
                    {alertsConfig?.status_message ?? 'External communication is not configured'}
                  </span>
                </div>
                <div className="flex items-center space-x-1.5 font-mono text-[10px]">
                  <span className="px-2 py-0.5 rounded bg-slate-800/90 text-slate-300 border border-slate-700">
                    Channel: {alertsConfig?.channel_type ?? 'NONE'}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-slate-800/90 text-slate-300 border border-slate-700">
                    Status: {alertsConfig?.integration_status ?? 'NOT_CONFIGURED'}
                  </span>
                </div>
              </div>
              <p className="text-slate-400 text-[11px] leading-relaxed">
                {alertsConfig?.is_configured
                  ? `Authenticated transport is active. Allowed recipients: ${alertsConfig?.allowlist_count}. Default settings send nothing without explicit approval.`
                  : 'Default settings send nothing and open no network connection (MUNICIPAL_ALERT_ENABLED=false). No official BBMP/GBA API or authorized mailbox credentials are connected. A local preview is not a municipal integration and must never be presented as one.'}
              </p>
            </div>

            {/* Mandatory Disclaimer */}
            <div className="p-3.5 rounded-xl bg-rose-950/35 border border-rose-800/60 text-rose-200 text-xs leading-relaxed space-y-1">
              <div className="flex items-center space-x-1.5 font-bold text-rose-300 text-[11px] uppercase tracking-wide">
                <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
                <span>Mandatory Advisory Notice & Analytical Disclaimer</span>
              </div>
              <p className="font-mono text-[11px]">
                {alertsConfig?.mandatory_disclaimer ??
                  'Advisory watch list, not a confirmed overflow. Scores rank wards by expected complaint surge next month and are not calibrated probabilities. On the project\'s locked test the model was not distinguishable from chance, so each ward needs a human check before action.'}
              </p>
            </div>

            {/* Alert Action Feedback Status */}
            {alertActionStatus && (
              <div className={`p-3 rounded-lg border text-xs flex items-center justify-between ${alertActionStatus.type === 'success'
                  ? 'bg-emerald-950/40 border-emerald-800 text-emerald-300'
                  : alertActionStatus.type === 'error'
                    ? 'bg-rose-950/40 border-rose-800 text-rose-300'
                    : 'bg-sky-950/40 border-sky-800 text-sky-300'
                }`}>
                <span>{alertActionStatus.text}</span>
                <button
                  onClick={() => setAlertActionStatus(null)}
                  className="text-slate-400 hover:text-white text-xs font-mono"
                >
                  Dismiss
                </button>
              </div>
            )}

            {/* Monthly Digest Generation Controls */}
            <div className="p-4 rounded-xl bg-slate-950/60 border border-slate-800 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-slate-300 uppercase tracking-wider font-mono">
                  Monthly Digest Generator
                </span>
                <span className="text-[10px] text-slate-500 font-mono">
                  Duplicate Prevention: 1 digest / month / recipient
                </span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-4 gap-2.5">
                <div>
                  <label className="block text-[10px] text-slate-400 mb-1 font-mono">Year</label>
                  <select
                    value={alertPeriodYear}
                    onChange={(e) => setAlertPeriodYear(Number(e.target.value))}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    <option value={2026}>2026</option>
                    <option value={2025}>2025</option>
                    <option value={2024}>2024</option>
                    <option value={2023}>2023</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] text-slate-400 mb-1 font-mono">Month</label>
                  <select
                    value={alertPeriodMonth}
                    onChange={(e) => setAlertPeriodMonth(Number(e.target.value))}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    {[12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1].map((m) => (
                      <option key={m} value={m}>
                        {m.toString().padStart(2, '0')} ({new Date(2024, m - 1).toLocaleString('default', { month: 'short' })})
                      </option>
                    ))}
                  </select>
                </div>
                <div className="md:col-span-2">
                  <label className="block text-[10px] text-slate-400 mb-1 font-mono">Recipient (Test or Allowlisted Mailbox)</label>
                  <div className="flex space-x-2">
                    <input
                      type="text"
                      value={alertRecipient}
                      onChange={(e) => setAlertRecipient(e.target.value)}
                      placeholder="sink-test@wastescope.local"
                      className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                    <button
                      onClick={handleGenerateDigest}
                      disabled={isAlertSubmitting || alertPreview?.short_alert?.would_send === false || alertPreview?.short_alert?.has_alert === false}
                      className="px-3 py-1.5 bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-800 disabled:text-slate-500 text-white rounded-lg text-xs font-semibold flex items-center space-x-1.5 transition-colors"
                    >
                      {isAlertSubmitting ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <FileText className="w-3.5 h-3.5" />
                      )}
                      <span>Draft</span>
                    </button>
                  </div>
                </div>
              </div>

              {/* Short Email Message Preview for Selected Period */}
              <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800 space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-mono font-bold text-slate-300 uppercase">
                    Email Message Preview ({alertPeriodYear}-{alertPeriodMonth.toString().padStart(2, '0')})
                  </span>
                  {alertPreview?.short_alert ? (
                    alertPreview.short_alert.would_send ? (
                      <span className="px-2 py-0.5 rounded bg-amber-950/70 text-amber-300 border border-amber-700/60 font-mono text-[10px]">
                        {alertPreview.short_alert.total_qualifying} alert ward(s) &bull; {alertPreview.short_alert.body.length} chars
                      </span>
                    ) : alertPreview.short_alert.has_alert ? (
                      <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 font-mono text-[10px]">
                        {alertPreview.short_alert.total_qualifying} alert ward(s) &bull; Below min ({alertPreview.short_alert.min_wards_for_email ?? 3})
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 font-mono text-[10px]">
                        Quiet Month
                      </span>
                    )
                  ) : null}
                </div>
                {alertPreview?.short_alert?.has_alert ? (
                  <div className="space-y-2">
                    {alertPreview.short_alert.would_send ? (
                      <pre className="p-2.5 rounded bg-slate-950 text-[11px] text-emerald-200 font-mono whitespace-pre-wrap border border-slate-800 leading-relaxed">
                        {`Subject: ${alertPreview.short_alert.subject}\n${alertPreview.short_alert.body}`}
                      </pre>
                    ) : (
                      <pre className="p-2.5 rounded bg-slate-950 text-[11px] text-slate-400 font-mono whitespace-pre-wrap border border-slate-800 leading-relaxed">
                        {alertPreview.short_alert.email_preview_text || alertPreview.short_alert.message}
                      </pre>
                    )}
                    {Array.isArray(alertPreview.short_alert.listed_wards) && alertPreview.short_alert.listed_wards.length > 0 && (
                      <>
                        {alertPreview.short_alert.would_send === false && (
                          <p className="text-[11px] text-slate-400">
                            Fewer than {alertPreview.short_alert.min_wards_for_email ?? 3} wards jumped, so no email would be sent. Listed here for information.
                          </p>
                        )}
                        <div className="p-2.5 rounded bg-slate-950/70 border border-slate-800 space-y-1.5">
                          <div className="text-[10px] font-mono uppercase text-slate-400 font-semibold">
                            Complaint-Type Breakdown (vs Prior 3-Mo Avg)
                          </div>
                          <div className="space-y-1">
                            {alertPreview.short_alert.listed_wards.map((w: any) => (
                              <div key={w.ward_id} className="flex flex-wrap items-center justify-between gap-1 text-[11px] font-mono bg-slate-900/70 px-2 py-1 rounded border border-slate-800/80">
                                <span className="text-slate-200 font-semibold flex flex-wrap items-center gap-1.5">
                                  <span>Ward {w.ward_id} {w.ward_name} (+{w.jump_rounded})</span>
                                  {w.is_chronic && (
                                    <span className="px-1.5 py-0.2 rounded bg-rose-950/80 text-rose-300 border border-rose-700/60 text-[9px]">
                                      chronic
                                    </span>
                                  )}
                                  {w.unusually_large && (
                                    <span
                                      title="Count is at least 100 and more than 5 times the ward's median of the previous 11 months. May be a real event or a batch-logging artefact."
                                      className="px-1.5 py-0.2 rounded bg-amber-950/80 text-amber-300 border border-amber-700/60 text-[9px] cursor-help"
                                    >
                                      Unusually large: verify source
                                    </span>
                                  )}
                                </span>
                                <div className="flex flex-wrap gap-1">
                                  {(w.breakdown || []).length > 0 ? (
                                    w.breakdown.map((b: any, idx: number) => (
                                      <span key={idx} className="px-1.5 py-0.5 rounded bg-amber-950/60 text-amber-200 border border-amber-800/50 text-[10px]">
                                        {b.short_name} +{b.diff_rounded}
                                      </span>
                                    ))
                                  ) : (
                                    <span className="text-slate-500 text-[10px]">no positive sub-category jump</span>
                                  )}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                        <p className="text-[10px] text-slate-400">
                          Based on complaint counts, which reflect reporting as well as waste. Not a confirmed blackspot.
                        </p>
                      </>
                    )}
                  </div>
                ) : (
                  <div className="p-2.5 rounded bg-slate-950 text-xs text-slate-400 font-mono border border-slate-800">
                    No alert this month
                  </div>
                )}
              </div>
            </div>

            {/* Generated Digests List & Active Digest Review */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* Left Column: Digests List */}
              <div className="md:col-span-1 space-y-2">
                <div className="flex items-center justify-between pb-1 border-b border-slate-800">
                  <span className="text-xs font-bold text-slate-400 font-mono uppercase">Digests ({alertsList.length})</span>
                  <button
                    onClick={fetchAlertsList}
                    className="text-[10px] text-amber-400 hover:text-amber-300 flex items-center space-x-1"
                  >
                    <RefreshCw className="w-3 h-3" />
                    <span>Refresh</span>
                  </button>
                </div>
                <div className="space-y-1.5 max-h-60 overflow-y-auto pr-1">
                  {alertsList.length === 0 ? (
                    <div className="p-3 text-center text-xs text-slate-500 bg-slate-950/40 rounded-lg border border-slate-800">
                      No digests generated yet. Generate a monthly draft above.
                    </div>
                  ) : (
                    alertsList.map((d) => (
                      <button
                        key={d.id}
                        onClick={() => fetchDigestDetail(d.id)}
                        className={`w-full text-left p-2.5 rounded-lg border transition-all text-xs space-y-1 ${selectedDigestId === d.id
                            ? 'bg-slate-800 border-amber-500/50 shadow-sm'
                            : 'bg-slate-950/60 border-slate-800/80 hover:bg-slate-800/50'
                          }`}
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-mono font-bold text-slate-200 text-[11px]">{d.reporting_period}</span>
                          <span className={`px-1.5 py-0.2 rounded text-[9px] font-bold uppercase ${d.status === 'Submitted'
                              ? 'bg-emerald-950/80 text-emerald-300 border border-emerald-700/60'
                              : d.status === 'Approved'
                                ? 'bg-sky-950/80 text-sky-300 border border-sky-700/60'
                                : d.status === 'Queued'
                                  ? 'bg-purple-950/80 text-purple-300 border border-purple-700/60'
                                  : d.status === 'Failed'
                                    ? 'bg-rose-950/80 text-rose-300 border border-rose-800'
                                    : 'bg-slate-800 text-slate-300 border border-slate-700'
                            }`}>
                            {d.status}
                          </span>
                        </div>
                        <div className="text-[10px] text-slate-400 font-mono truncate">{d.recipient}</div>
                        <div className="text-[9px] text-slate-500 font-mono truncate">{d.alert_reference}</div>
                      </button>
                    ))
                  )}
                </div>
              </div>

              {/* Right Column: Digest Detail & Human Approval Gate */}
              <div className="md:col-span-2 space-y-3">
                {digestDetail ? (
                  <div className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 space-y-3">
                    {/* Header info */}
                    <div className="flex items-start justify-between pb-2 border-b border-slate-800">
                      <div>
                        <div className="flex items-center space-x-2">
                          <span className="font-mono font-bold text-amber-400 text-sm">{digestDetail.alert_reference}</span>
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${digestDetail.status === 'Submitted'
                              ? 'bg-emerald-950 text-emerald-300 border border-emerald-700'
                              : digestDetail.status === 'Approved'
                                ? 'bg-sky-950 text-sky-300 border border-sky-700'
                                : digestDetail.status === 'Queued'
                                  ? 'bg-purple-950 text-purple-300 border border-purple-700'
                                  : digestDetail.status === 'Failed'
                                    ? 'bg-rose-950 text-rose-300 border border-rose-800'
                                    : 'bg-slate-800 text-slate-300 border border-slate-700'
                            }`}>
                            {digestDetail.status}
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-400 mt-0.5">
                          Period: {digestDetail.reporting_period} &bull; Recipient: <span className="font-mono text-slate-300">{digestDetail.recipient}</span>
                        </p>
                      </div>
                      <div className="text-right text-[10px] font-mono text-slate-500">
                        Retries: {digestDetail.retry_count}/{digestDetail.max_retries}
                      </div>
                    </div>

                    {/* Status Reason & Provider Response */}
                    {digestDetail.status_reason && (
                      <div className="p-2.5 rounded bg-slate-900 border border-slate-800 text-[11px] space-y-0.5">
                        <span className="text-slate-500 font-mono text-[9px] uppercase">Status Detail / Provider Response:</span>
                        <p className="font-mono text-slate-300 text-[10px] break-all">{digestDetail.status_reason}</p>
                      </div>
                    )}

                    {/* Human Approval Gate Controls */}
                    <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-300 flex items-center space-x-1.5">
                          <CheckCircle className="w-3.5 h-3.5 text-sky-400" />
                          <span>Human Approval Gate</span>
                        </span>
                        {digestDetail.approved_by ? (
                          <span className="text-[10px] font-mono text-emerald-400">
                            Approved by: {digestDetail.approved_by}
                          </span>
                        ) : (
                          <span className="text-[10px] font-mono text-amber-400">
                            Awaiting Authorized Human Approval
                          </span>
                        )}
                      </div>

                      {digestDetail.status === 'Draft' || digestDetail.status === 'Pending approval' ? (
                        <div className="flex space-x-2 pt-1">
                          <input
                            type="text"
                            placeholder="Authorized Reviewer Name / Designation"
                            value={approverName}
                            onChange={(e) => setApproverName(e.target.value)}
                            className="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1 text-xs text-slate-200"
                          />
                          <button
                            onClick={() => handleApproveDigest(digestDetail.id)}
                            disabled={isAlertSubmitting || !approverName.trim()}
                            className="px-3 py-1 bg-sky-600 hover:bg-sky-500 disabled:bg-slate-800 disabled:text-slate-500 text-white rounded-lg text-xs font-semibold transition-colors"
                          >
                            Approve
                          </button>
                        </div>
                      ) : null}

                      {/* Dispatch Button */}
                      <div className="pt-2 flex items-center justify-between border-t border-slate-800">
                        <span className="text-[11px] text-slate-400">
                          {digestDetail.has_alert === false
                            ? 'No alert this month — sending disabled.'
                            : digestDetail.status === 'Approved'
                              ? 'Digest is approved. Ready for transport dispatch.'
                              : digestDetail.status === 'Submitted'
                                ? `Accepted by mail provider on ${digestDetail.dispatched_at ?? 'today'}.`
                                : 'Approval required before transmission.'}
                        </span>
                        <button
                          onClick={() => handleDispatchDigest(digestDetail.id)}
                          disabled={
                            isAlertSubmitting ||
                            digestDetail.status !== 'Approved' ||
                            !alertsConfig?.is_configured ||
                            digestDetail.has_alert === false
                          }
                          className="px-3 py-1.5 bg-purple-600 hover:bg-purple-500 disabled:bg-slate-800 disabled:text-slate-500 text-white rounded-lg text-xs font-semibold flex items-center space-x-1.5 transition-colors"
                          title={
                            digestDetail.has_alert === false
                              ? 'No alert this month'
                              : !alertsConfig?.is_configured
                                ? 'External communication is not configured'
                                : 'Dispatch'
                          }
                        >
                          <Send className="w-3.5 h-3.5" />
                          <span>Dispatch Alert</span>
                        </button>
                      </div>
                    </div>

                    {/* Short Email Payload Preview */}
                    <div className="space-y-1.5">
                      <span className="text-xs font-semibold text-slate-300">Short Email Message</span>
                      {digestDetail.has_alert === false ? (
                        <div className="p-2.5 rounded-lg bg-slate-950 text-xs text-slate-400 font-mono border border-slate-800">
                          No alert this month
                        </div>
                      ) : (
                        <pre className="p-2.5 rounded-lg bg-slate-950 text-[11px] text-emerald-200 font-mono whitespace-pre-wrap border border-slate-800 leading-relaxed">
                          {`Subject: ${digestDetail.short_subject || ''}\n${digestDetail.short_body || ''}`}
                        </pre>
                      )}
                    </div>

                    {/* Preview Content Preview (Full Watch List) */}
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-300">Digest Payload Preview</span>
                        <span className="text-[10px] text-slate-500 font-mono">
                          {digestDetail.content?.flagged_wards_count ?? 0} Flagged Wards
                        </span>
                      </div>
                      <pre className="p-3 rounded-lg bg-slate-950 text-[10px] text-slate-300 font-mono max-h-56 overflow-y-auto whitespace-pre-wrap border border-slate-800 leading-relaxed">
                        {digestDetail.preview_text || 'Preview loading...'}
                      </pre>
                    </div>

                    {/* Audit Log Trail */}
                    <div className="space-y-1.5 pt-2 border-t border-slate-800">
                      <span className="text-xs font-semibold text-slate-300 font-mono uppercase">
                        Immutable Audit Log ({digestDetail.audit_logs?.length ?? 0})
                      </span>
                      <div className="space-y-1 max-h-36 overflow-y-auto">
                        {(digestDetail.audit_logs || []).map((l: any) => (
                          <div key={l.id} className="p-2 rounded bg-slate-950/60 border border-slate-800/80 text-[10px] font-mono space-y-0.5">
                            <div className="flex items-center justify-between text-slate-400">
                              <span className="font-bold text-amber-400">{l.action}</span>
                              <span>{l.actor} &bull; {l.created_at}</span>
                            </div>
                            <div className="text-slate-300 text-[9px]">{l.details}</div>
                            {l.provider_response && (
                              <div className="text-emerald-400/90 text-[9px] truncate">
                                Provider: {l.provider_response}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="p-8 text-center text-xs text-slate-500 bg-slate-950/40 rounded-xl border border-slate-800">
                    Select a digest from the left or generate a new draft to review.
                  </div>
                )}
              </div>
            </div>

            {/* Modal Footer */}
            <div className="pt-3 border-t border-slate-800 flex items-center justify-between text-[11px] text-slate-500 font-mono">
              <div>
                Boundary: BBMP-198-2015 &bull; Ward routing to 369 wards: <span className="text-rose-400">BLOCKED</span>
              </div>
              <button
                onClick={() => setShowAlertsModal(false)}
                className="px-4 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg border border-slate-700 transition-colors"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}


      {/* Right Side Panel: Tabbed or Contextual for Ward Details & YOLO Detection */}
      {(selectedWard || showDetectPanel) && (
        <aside className="absolute top-4 right-4 z-30 bg-slate-900/95 backdrop-blur-md text-white p-4 rounded-xl shadow-2xl border border-slate-700/60 max-w-md w-full animate-in fade-in slide-in-from-right duration-200 overflow-y-auto max-h-[calc(100vh-2rem)]">
          {/* Top Segmented Tab Switcher when both are available */}
          {selectedWard && showDetectPanel && (
            <div className="flex items-center p-1 mb-4 bg-slate-950 rounded-lg border border-slate-800 text-xs">
              <button
                id="tab-ward-details"
                onClick={() => setActiveSideTab('ward')}
                className={`flex-1 py-1.5 px-3 rounded-md font-medium transition-colors flex items-center justify-center space-x-1.5 ${activeSideTab === 'ward'
                    ? 'bg-slate-800 text-white shadow-sm font-semibold'
                    : 'text-slate-400 hover:text-slate-200'
                  }`}
              >
                <MapPin className="w-3.5 h-3.5 text-emerald-400" />
                <span className="truncate">Ward #{selectedWard.ward_id}</span>
              </button>
              <button
                id="tab-yolo-detection"
                onClick={() => setActiveSideTab('yolo')}
                className={`flex-1 py-1.5 px-3 rounded-md font-medium transition-colors flex items-center justify-center space-x-1.5 ${activeSideTab === 'yolo'
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 shadow-sm font-semibold'
                    : 'text-slate-400 hover:text-slate-200'
                  }`}
              >
                <Camera className="w-3.5 h-3.5 text-emerald-400" />
                <span>YOLO Detection</span>
              </button>
            </div>
          )}

          {/* Ward Details View */}
          {selectedWard && (!showDetectPanel || activeSideTab === 'ward') && (
            <div>
              <div className="flex items-start justify-between pb-3 border-b border-slate-800">
                <div>
                  <div className="flex items-center space-x-1.5 text-xs text-slate-400 font-mono">
                    <MapPin className="w-3.5 h-3.5 text-emerald-400" />
                    <span>Ward #{selectedWard.ward_id}</span>
                  </div>
                  <h2 className="text-lg font-extrabold text-white mt-0.5">{selectedWard.ward_name}</h2>
                </div>
                <button
                  id="close-ward-panel-btn"
                  onClick={() => {
                    setSelectedWard(null);
                    setWardHistory([]);
                    setExplanation(null);
                    if (map.current && map.current.getLayer('wards-highlight')) {
                      map.current.setFilter('wards-highlight', ['==', ['get', 'ward_id'], -1]);
                    }
                  }}
                  className="p-1 text-slate-400 hover:text-white bg-slate-800 hover:bg-slate-700 rounded-lg transition-colors"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {/* Quick Action: Audit Ward with YOLO */}
              <button
                id="btn-audit-ward-yolo"
                onClick={() => {
                  setDetectWardId(selectedWard.ward_id);
                  setShowDetectPanel(true);
                  setActiveSideTab('yolo');
                }}
                className="w-full mt-3 flex items-center justify-center space-x-2 py-2 px-3 bg-emerald-950/60 hover:bg-emerald-900/80 border border-emerald-700/60 rounded-lg text-xs font-semibold text-emerald-200 transition-colors shadow-sm"
              >
                <Camera className="w-4 h-4 text-emerald-400" />
                <span>Audit Ward #{selectedWard.ward_id} with YOLO</span>
              </button>

              <div className="mt-3 space-y-3 text-sm">
                {/* Group 1: Model score & prediction blocks (month from API) */}
                <div className="text-[11px] font-semibold text-sky-300 bg-sky-950/40 border border-sky-800/50 rounded px-2.5 py-1">
                  Model score for {explanation?.feature_period || featurePeriod} (latest month with weather data)
                </div>

                {selectedWard.has_grievance_data === false ? (
                  <div className="bg-slate-950 p-4 rounded-lg border border-amber-800/60 bg-amber-950/20 text-center">
                    <div className="inline-flex items-center space-x-1.5 text-amber-300 font-bold text-sm mb-1">
                      <AlertTriangle className="w-4 h-4 text-amber-400" />
                      <span>No grievance data (locality name unmapped)</span>
                    </div>
                    <p className="text-xs text-slate-400 mt-1">
                      Citizen complaints for this ward could not be linked to 198-ward boundaries. Excluded from risk ranking.
                    </p>
                  </div>
                ) : (
                  <>
                    {/* Risk Probability Gauge */}
                    <div className="bg-slate-950 p-3 rounded-lg border border-slate-800">
                      <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                        <span>Surge score (uncalibrated):</span>
                        <span className="font-mono font-bold text-white">
                          {selectedWard.score_status === 'not available' || selectedWard.reason
                            ? `Not available (${selectedWard.reason || 'weather not available for this month'})`
                            : selectedWard.predicted_probability != null
                              ? selectedWard.predicted_probability.toFixed(4)
                              : 'N/A'}
                        </span>
                      </div>
                      <div className="w-full bg-slate-800 h-2.5 rounded-full overflow-hidden">
                        <div
                          className={`h-full transition-all duration-500 ${selectedWard.is_flagged ? 'bg-gradient-to-r from-orange-500 to-rose-600' : 'bg-gradient-to-r from-amber-400 to-orange-500'
                            }`}
                          style={{ width: `${Math.min(100, Math.max(5, (selectedWard.predicted_probability ?? 0) * 100))}%` }}
                        />
                      </div>
                      <div className="mt-1 text-[10px] text-slate-500 font-mono text-right">
                        Raw Score: {selectedWard.predicted_probability != null ? selectedWard.predicted_probability.toFixed(6) : 'N/A'}
                      </div>
                    </div>

                    {/* Risk Flag Status Badge */}
                    <div className="flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-xs font-medium text-slate-400">Risk Classification:</span>
                      {selectedWard.is_flagged ? (
                        <span className="inline-flex items-center space-x-1 bg-rose-950/80 text-rose-300 border border-rose-800 px-2.5 py-1 rounded-md text-xs font-bold shadow-sm">
                          <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
                          <span>HIGH RISK (TOP 25%)</span>
                        </span>
                      ) : (
                        <span className="inline-flex items-center space-x-1 bg-emerald-950/80 text-emerald-300 border border-emerald-800 px-2.5 py-1 rounded-md text-xs font-semibold">
                          <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
                          <span>NORMAL RISK</span>
                        </span>
                      )}
                    </div>
                  </>
                )}

                {/* Trend & Collection Backlog Indicators */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  {/* Trend / Momentum Indicator */}
                  <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex flex-col justify-between">
                    <div className="text-[11px] font-semibold text-slate-400 flex items-center space-x-1.5 mb-1">
                      <TrendingUp className="w-3.5 h-3.5 text-sky-400" />
                      <span>Monthly Trend</span>
                    </div>
                    {selectedWard.low_baseline ? (
                      <div>
                        <div
                          id="ward-trend-indicator"
                          className="text-xs font-extrabold text-amber-300 flex items-center space-x-1"
                        >
                          <span>Low baseline - interpret with caution</span>
                        </div>
                        <div className="text-[10px] text-slate-500 font-mono mt-0.5">
                          vs 3-mo rolling avg (≤ 15 complaints/mo)
                        </div>
                      </div>
                    ) : selectedWard.momentum_pct !== null && selectedWard.momentum_pct !== undefined ? (
                      (() => {
                        const pct = Math.round(selectedWard.momentum_pct * 100);
                        const isAbove = pct >= 0;
                        const sign = isAbove ? `+${pct}%` : `${pct}%`;
                        const text = `Trend: ${sign} ${isAbove ? 'above' : 'below'} baseline`;
                        const isHighSurge = pct >= 15;
                        const isDeepDrop = pct <= -15;

                        return (
                          <div>
                            <div
                              id="ward-trend-indicator"
                              className={`text-xs font-extrabold flex items-center space-x-1 ${isHighSurge
                                  ? 'text-rose-400'
                                  : isDeepDrop
                                    ? 'text-emerald-400'
                                    : 'text-sky-300'
                                }`}
                            >
                              <span>{text}</span>
                            </div>
                            <div className="text-[10px] text-slate-500 font-mono mt-0.5">
                              vs 3-mo rolling avg
                            </div>
                          </div>
                        );
                      })()
                    ) : (
                      <div>
                        <div id="ward-trend-indicator" className="text-xs font-medium text-slate-400 italic">
                          Trend: Baseline establishing
                        </div>
                        <div className="text-[10px] text-slate-500 font-mono mt-0.5">
                          Initial observation period
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Collection Backlog Indicator */}
                  <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex flex-col justify-between">
                    <div className="text-[11px] font-semibold text-slate-400 flex items-center space-x-1.5 mb-1">
                      <Clock className="w-3.5 h-3.5 text-amber-400" />
                      <span>Collection Backlog</span>
                    </div>
                    {selectedWard.backlog_trend !== null && selectedWard.backlog_trend !== undefined ? (
                      (() => {
                        const val = selectedWard.backlog_trend;
                        // +/-1 standard deviation (0.0186) of cross-ward distribution cut-offs
                        const status = val < -0.0186 ? 'worsening' : val > 0.0186 ? 'improving' : 'stable';
                        const pctPt = (val * 100).toFixed(1);
                        const signPt = val > 0 ? `+${pctPt}%` : `${pctPt}%`;

                        return (
                          <div>
                            <div
                              id="ward-backlog-indicator"
                              className={`text-xs font-extrabold capitalize ${status === 'worsening'
                                  ? 'text-amber-400'
                                  : status === 'improving'
                                    ? 'text-emerald-400'
                                    : 'text-slate-300'
                                }`}
                            >
                              Collection backlog: {status}
                            </div>
                            <div className="text-[10px] text-slate-500 font-mono mt-0.5">
                              {signPt} MoM resolution rate (smoothed)
                            </div>
                          </div>
                        );
                      })()
                    ) : (
                      <div>
                        <div id="ward-backlog-indicator" className="text-xs font-medium text-slate-400 italic">
                          Insufficient volume
                        </div>
                        <div className="text-[10px] text-slate-500 font-mono mt-0.5">
                          &lt; 10 complaints/mo threshold
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* SHAP "Why This Prediction" Section */}
                <div className="bg-slate-950 p-3.5 rounded-lg border border-slate-800 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-1.5 text-xs font-bold text-slate-200">
                      <HelpCircle className="w-4 h-4 text-amber-400" />
                      <span>Why This Prediction?</span>
                    </div>
                    <div className="flex items-center space-x-2">
                      <span className="text-[10px] text-slate-400 font-mono bg-slate-900 px-2 py-0.5 rounded border border-slate-800">
                        Log-Odds Scale
                      </span>
                      {loadingExplanation && <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-400" />}
                    </div>
                  </div>

                  {loadingExplanation ? (
                    <div className="h-20 flex items-center justify-center text-xs text-slate-500 font-mono">
                      Computing SHAP feature contributions...
                    </div>
                  ) : explanation && explanation.top_features && explanation.top_features.length > 0 ? (
                    <div className="space-y-2.5 pt-0.5">
                      {explanation.top_features.slice(0, 3).map((item, idx) => {
                        const isUp = item.direction === 'up';
                        const maxAbsShap = Math.max(...explanation.top_features.map((f) => Math.abs(f.shap_value)), 0.1);
                        const barWidthPct = Math.min(100, Math.max(15, (Math.abs(item.shap_value) / maxAbsShap) * 100));

                        return (
                          <div key={idx} className="bg-slate-900/60 p-2 rounded-md border border-slate-800/80 space-y-1">
                            <div className="flex items-center justify-between text-xs">
                              <span className="font-semibold text-slate-200 truncate max-w-[190px]" title={item.label}>
                                {item.label}
                              </span>
                              <span className={`font-mono text-[11px] font-bold ${isUp ? 'text-rose-400' : 'text-emerald-400'}`}>
                                {isUp ? `+${item.shap_value.toFixed(2)} log-odds` : `${item.shap_value.toFixed(2)} log-odds`}
                              </span>
                            </div>
                            {/* Horizontal Bar Visualizer */}
                            <div className="w-full bg-slate-950 h-2 rounded-full overflow-hidden p-0.5 border border-slate-800/80">
                              <div
                                className={`h-full rounded-full transition-all duration-300 ${isUp ? 'bg-gradient-to-r from-orange-500 to-rose-500' : 'bg-gradient-to-r from-teal-400 to-emerald-500'
                                  }`}
                                style={{ width: `${barWidthPct}%` }}
                              />
                            </div>
                            <div className="flex justify-between text-[10px] text-slate-400 font-mono pt-0.5">
                              <span>Val: {typeof item.value === 'number' ? item.value.toLocaleString() : item.value}</span>
                              <span className={isUp ? 'text-rose-300 font-bold' : 'text-emerald-300 font-bold'}>
                                {isUp ? '▲ Increases Risk' : '▼ Decreases Risk'}
                              </span>
                            </div>
                            {item.label?.toLowerCase().includes('population') && (
                              <div className="text-[10px] text-amber-400/90 italic font-mono pt-0.5">
                                * modelled estimate; unreliable for small wards
                              </div>
                            )}
                          </div>
                        );
                      })}

                      {/* Low-Baseline Sensitivity Caveat Banner */}
                      {explanation.baseline_caveat && (
                        <div className="mt-2.5 p-2.5 bg-amber-950/70 border border-amber-800/80 rounded-md text-amber-200 text-xs flex items-start space-x-2">
                          <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                          <div className="leading-tight text-[11px]">
                            <span className="font-bold text-amber-300">Baseline Fragility Caution: </span>
                            {explanation.baseline_caveat}
                          </div>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="h-16 flex items-center justify-center text-xs text-slate-500 italic text-center px-2">
                      {explanation?.reason || 'No feature explanations available'}
                    </div>
                  )}
                </div>

                {/* Group 2: 12-Month Ward Profile (month from profile API) */}
                {(() => {
                  const wp = wardProfilesMap[selectedWard.ward_id];
                  if (!wp) return null;
                  const classLabel = wp.chronic_class ?? wp.chronic_status ?? 'insufficient history';
                  return (
                    <>
                      <div className="text-[11px] font-semibold text-emerald-300 bg-emerald-950/40 border border-emerald-800/50 rounded px-2.5 py-1">
                        12-Mo Complaint Profile for {wardProfileMeta?.month ?? ''} (12-month window)
                      </div>
                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
                        <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                          <span className="font-semibold text-slate-300">12-Mo Complaint Profile</span>
                          <span>{wardProfileMeta?.month ?? ''}</span>
                        </div>
                        <div className="flex flex-wrap gap-1.5 text-[11px] font-mono">
                          <span className={`px-2 py-0.5 rounded border font-semibold ${classLabel === 'chronic'
                              ? 'bg-rose-950/70 text-rose-300 border-rose-700/70'
                              : classLabel === 'recurring'
                                ? 'bg-amber-950/70 text-amber-300 border-amber-700/70'
                                : classLabel === 'occasional'
                                  ? 'bg-sky-950/70 text-sky-300 border-sky-700/70'
                                  : 'bg-slate-800 text-slate-300 border-slate-700'
                            }`}>
                            Class: {classLabel}
                          </span>
                          {wp.is_spike_only && (
                            <span className="px-2 py-0.5 rounded border bg-purple-950/70 text-purple-300 border-purple-700/70 font-semibold">
                              spike_only
                            </span>
                          )}
                          <span className="px-2 py-0.5 rounded border bg-emerald-950/60 text-emerald-300 border-emerald-700/60 font-semibold">
                            Type: {wp.problem_type}
                          </span>
                        </div>
                        {wp.shares && (
                          <div className="grid grid-cols-3 gap-1.5 text-[10px] font-mono text-slate-300">
                            <div className="bg-slate-900/80 px-2 py-1 rounded border border-slate-800/80">
                              <div className="text-slate-500">Missed pickup</div>
                              <div className="font-bold">{(wp.shares.missed_pickup * 100).toFixed(1)}%</div>
                            </div>
                            <div className="bg-slate-900/80 px-2 py-1 rounded border border-slate-800/80">
                              <div className="text-slate-500">Dumping</div>
                              <div className="font-bold">{(wp.shares.dumping * 100).toFixed(1)}%</div>
                            </div>
                            <div className="bg-slate-900/80 px-2 py-1 rounded border border-slate-800/80">
                              <div className="text-slate-500">Sweeping</div>
                              <div className="font-bold">{(wp.shares.sweeping * 100).toFixed(1)}%</div>
                            </div>
                          </div>
                        )}
                        <p className="text-[10px] text-slate-400 leading-snug">
                          Based on complaint counts, which reflect reporting as well as waste. Not a confirmed blackspot.
                        </p>
                      </div>
                    </>
                  );
                })()}

                {/* 12-Month Population-Adjusted Ranking */}
                {(() => {
                  const wa = wardAdjustedMap[selectedWard.ward_id];
                  if (!wa) return null;
                  const totalN = adjustedRankingMeta?.total_wards ?? 198;
                  const eligE = adjustedRankingMeta?.eligible_count ?? 0;
                  return (
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1.5">
                      <p className="text-[11px] font-mono text-slate-200 leading-snug">
                        {wa.eligible && wa.rate_per_1000 != null
                          ? `12-month complaints: ${wa.raw} (rank ${wa.raw_rank} of ${totalN}). Per 1,000 residents (2011 census): ${Number(wa.rate_per_1000).toFixed(1)} (rank ${wa.adjusted_rank} of ${eligE})`
                          : `12-month complaints: ${wa.raw} (rank ${wa.raw_rank} of ${totalN}). Per 1,000 residents (2011 census): not ranked (${wa.exclusion_reason})`}
                      </p>
                      <p className="text-[10px] text-slate-400 leading-snug">
                        Population is the 2011 census count, which is old; outer wards have grown since. Complaints reflect reporting as well as waste. This is not a measure of how much garbage there is.
                      </p>
                    </div>
                  );
                })()}

                {/* Spatial Cluster & Neighbour Similarity */}
                {(() => {
                  const wc = wardClustersMap[selectedWard.ward_id];
                  if (!wc) return null;
                  const ctype = wc.cluster_type || 'not significant';
                  const badgeStyle =
                    ctype === 'high-high'
                      ? 'bg-rose-950/80 text-rose-300 border-rose-700/80'
                      : ctype === 'low-low'
                        ? 'bg-blue-950/80 text-blue-300 border-blue-700/80'
                        : ctype === 'high-low'
                          ? 'bg-amber-950/80 text-amber-300 border-amber-700/80'
                          : ctype === 'low-high'
                            ? 'bg-cyan-950/80 text-cyan-300 border-cyan-700/80'
                            : 'bg-slate-800 text-slate-300 border-slate-700';
                  return (
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
                      <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                        <span className="font-semibold text-slate-300">Spatial Cluster ({clustersData?.month ?? ''})</span>
                        <span>p={typeof wc.pseudo_p === 'number' ? wc.pseudo_p.toFixed(3) : 'N/A'}</span>
                      </div>
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className={`px-2 py-0.5 rounded border font-semibold ${badgeStyle}`}>
                          {ctype}
                        </span>
                        <span className="text-slate-400">3-mo mean: {wc.mean_3mo_complaints}</span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5 text-[10px] font-mono text-slate-300">
                        <div className="bg-slate-900/80 px-2 py-1 rounded border border-slate-800/80">
                          <div className="text-slate-500">Neighbours</div>
                          <div className="font-bold">{wc.neighbour_count}</div>
                        </div>
                        <div className="bg-slate-900/80 px-2 py-1 rounded border border-slate-800/80">
                          <div className="text-slate-500">Same class</div>
                          <div className="font-bold">{wc.same_chronic_class_neighbours}</div>
                        </div>
                        <div className="bg-slate-900/80 px-2 py-1 rounded border border-slate-800/80">
                          <div className="text-slate-500">Same type</div>
                          <div className="font-bold">{wc.same_problem_type_neighbours}</div>
                        </div>
                      </div>
                      <p className="text-[10px] text-slate-400 leading-snug">
                        Clusters of neighbouring wards with similar complaint counts. Counts reflect reporting as well as waste, and ward size and shape affect the result. Not confirmed blackspots.
                      </p>
                    </div>
                  );
                })()}

                {/* Data Quality Artifact Warning Banner */}
                {hasDataQualityAnomalies && (
                  <div className="bg-amber-950/70 border border-amber-800/80 p-3 rounded-lg text-amber-200 text-xs flex items-start space-x-2.5">
                    <AlertCircle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                    <div>
                      <div className="font-bold text-amber-300">Data-Quality Anomaly Detected</div>
                      <div className="text-[11px] text-amber-200/90 leading-tight mt-0.5">
                        Certain months (e.g. Nov 2023–Feb 2024) contain municipal batch-logging artifacts. They are visually flagged in amber below and were excluded from training.
                      </div>
                    </div>
                  </div>
                )}

                {/* Monthly Historical Complaints Trend Chart */}
                <div className="bg-slate-950 p-3.5 rounded-lg border border-slate-800">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center space-x-1.5 font-bold text-xs text-slate-200">
                      <TrendingUp className="w-4 h-4 text-sky-400" />
                      <span>Monthly Historical Complaints (2023 to Jul 2026)</span>
                    </div>
                    {loadingHistory && <Loader2 className="w-3.5 h-3.5 animate-spin text-sky-400" />}
                  </div>

                  {loadingHistory ? (
                    <div className="h-32 flex items-center justify-center text-xs text-slate-500 font-mono">
                      Loading history data...
                    </div>
                  ) : wardHistory.length > 0 ? (
                    <div>
                      <WardHistoryChart
                        history={wardHistory}
                        onHoverPoint={(pt) => setActiveHoverPoint(pt)}
                      />

                      <div className="mt-2 pt-2 border-t border-slate-800/80 text-[11px] font-mono">
                        {activeHoverPoint ? (
                          <div className="space-y-1">
                            <div className="flex items-center justify-between">
                              <span className="text-slate-300 font-bold">{activeHoverPoint.period}:</span>
                              <span className="text-sky-300 font-semibold">{activeHoverPoint.garbage_complaints} complaints</span>
                              {activeHoverPoint.is_blackspot_next_month_v2 === 1 && (
                                <span className="text-rose-400 font-bold text-[10px]">⚠️ Surge Next Mo</span>
                              )}
                              {activeHoverPoint.data_quality_flag && (
                                <span className="text-amber-400 font-bold text-[10px]">⚠️ Artifact</span>
                              )}
                              {activeHoverPoint.period === '2024-12' && (
                                <span className="text-slate-400 font-bold text-[10px]">📌 Forecast Base</span>
                              )}
                            </div>
                            <div className="flex items-center justify-between text-[10px] text-slate-400 border-t border-slate-850 pt-1">
                              <span>
                                Trend:{' '}
                                {activeHoverPoint.low_baseline ? (
                                  <span className="text-amber-300 font-semibold">Low baseline</span>
                                ) : activeHoverPoint.momentum_pct !== null && activeHoverPoint.momentum_pct !== undefined ? (
                                  <span className={activeHoverPoint.momentum_pct > 0.15 ? 'text-rose-300 font-semibold' : activeHoverPoint.momentum_pct < -0.15 ? 'text-emerald-300 font-semibold' : 'text-slate-300'}>
                                    {activeHoverPoint.momentum_pct >= 0 ? '+' : ''}{(activeHoverPoint.momentum_pct * 100).toFixed(0)}% vs baseline
                                  </span>
                                ) : (
                                  <span className="text-slate-500 italic">baseline</span>
                                )}
                              </span>
                              <span>
                                Backlog:{' '}
                                {activeHoverPoint.backlog_trend !== null && activeHoverPoint.backlog_trend !== undefined ? (
                                  <span className={activeHoverPoint.backlog_trend < -0.0186 ? 'text-amber-300 font-semibold' : activeHoverPoint.backlog_trend > 0.0186 ? 'text-emerald-300 font-semibold' : 'text-slate-300'}>
                                    {activeHoverPoint.backlog_trend < -0.0186 ? 'worsening' : activeHoverPoint.backlog_trend > 0.0186 ? 'improving' : 'stable'}
                                  </span>
                                ) : (
                                  <span className="text-slate-500 italic">Insufficient volume</span>
                                )}
                              </span>
                            </div>
                          </div>
                        ) : (
                          <span className="text-slate-500 text-[10px] italic">Hover over dots to view monthly details & indicators</span>
                        )}
                      </div>

                      <div className="mt-2.5 pt-2 border-t border-slate-800/60 grid grid-cols-3 gap-1 text-[10px] text-slate-400">
                        <div className="flex items-center space-x-1">
                          <span className="w-2 h-2 rounded-full bg-sky-400 inline-block" />
                          <span>Complaints</span>
                        </div>
                        <div className="flex items-center space-x-1">
                          <span className="w-2 h-2 rounded-full bg-rose-500 inline-block ring-2 ring-rose-900" />
                          <span className="text-rose-300 font-semibold">Surge (Target=1)</span>
                        </div>
                        <div className="flex items-center space-x-1">
                          <span className="w-2.5 h-2.5 rounded-xs bg-amber-500 inline-block border border-amber-300" />
                          <span className="text-amber-300 font-semibold">Data Artifact</span>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="h-32 flex items-center justify-center text-xs text-slate-500">
                      No historical data available
                    </div>
                  )}
                </div>

                <div className="text-[11px] text-slate-400 bg-slate-800/40 p-2.5 rounded-lg border border-slate-800 leading-normal">
                  💡 Historical trends display monthly complaint volume. High-risk forecast for <span className="font-semibold text-slate-200">{forecastPeriod}</span> is computed from <span className="font-semibold text-slate-200">{featurePeriod}</span> metrics.
                </div>
              </div>
            </div>
          )}

          {/* YOLO Waste Detection View */}
          {showDetectPanel && (!selectedWard || activeSideTab === 'yolo') && (
            <div className="space-y-4">
              {/* Header */}
              <div className="flex items-start justify-between pb-3 border-b border-slate-800">
                <div className="flex items-center space-x-2.5">
                  <div className="p-2 bg-emerald-500/10 border border-emerald-500/20 rounded-lg text-emerald-400">
                    <Camera className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="flex items-center space-x-2">
                      <h2 className="text-base font-extrabold text-white">TACO YOLOv8 Detector</h2>
                      <span className="text-[10px] font-mono bg-emerald-950 text-emerald-300 border border-emerald-800/80 px-1.5 py-0.5 rounded">
                        v8.0 TACO
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-0.5">
                      Upload street or waste scenes for automated litter detection
                    </p>
                  </div>
                </div>
                <button
                  id="close-yolo-panel-btn"
                  onClick={() => setShowDetectPanel(false)}
                  className="p-1 text-slate-400 hover:text-white bg-slate-800 hover:bg-slate-700 rounded-lg transition-colors"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {/* Target Ward Selector */}
              <div className="space-y-1.5">
                <label htmlFor="detect-ward-select" className="flex items-center justify-between text-xs font-semibold text-slate-300">
                  <span className="flex items-center space-x-1.5">
                    <MapPin className="w-3.5 h-3.5 text-emerald-400" />
                    <span>Target BBMP Ward</span>
                  </span>
                  <span className="text-[10px] text-slate-500 font-normal">Optional</span>
                </label>
                <select
                  id="detect-ward-select"
                  value={detectWardId}
                  onChange={(e) => setDetectWardId(e.target.value === '' ? '' : Number(e.target.value))}
                  className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500 transition-colors"
                >
                  <option value="">-- Optional: No Ward Assigned --</option>
                  {allWardsList.map((w) => (
                    <option key={w.ward_id} value={w.ward_id}>
                      Ward #{w.ward_id}: {w.ward_name}
                    </option>
                  ))}
                </select>
              </div>

              {/* Confidence Threshold Slider */}
              <div className="space-y-1.5 bg-slate-950 p-3 rounded-lg border border-slate-800">
                <div className="flex items-center justify-between text-xs">
                  <div className="flex items-center space-x-1.5 text-slate-300 font-semibold">
                    <Sliders className="w-3.5 h-3.5 text-sky-400" />
                    <span>Confidence Threshold</span>
                  </div>
                  <span className="font-mono font-bold text-emerald-400 bg-slate-900 px-2 py-0.5 rounded border border-slate-800 text-xs">
                    {(detectConfThreshold * 100).toFixed(0)}% ({detectConfThreshold.toFixed(2)})
                  </span>
                </div>
                <input
                  id="detect-conf-slider"
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.05"
                  value={detectConfThreshold}
                  onChange={(e) => setDetectConfThreshold(parseFloat(e.target.value))}
                  className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-emerald-500"
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                  <span>5% (High Recall)</span>
                  <button
                    type="button"
                    onClick={() => setDetectConfThreshold(0.30)}
                    className="text-slate-400 hover:text-emerald-400 underline decoration-slate-600 transition-colors"
                  >
                    Default: 30% (0.30)
                  </button>
                  <span>95% (High Precision)</span>
                </div>
              </div>

              {/* Image Upload Dropzone */}
              <div className="space-y-1.5">
                <label className="flex items-center space-x-1.5 text-xs font-semibold text-slate-300">
                  <UploadCloud className="w-3.5 h-3.5 text-emerald-400" />
                  <span>Waste Scene Image</span>
                </label>
                <input
                  ref={fileInputRef}
                  id="yolo-file-input"
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
                {!detectFile ? (
                  <div
                    id="yolo-dropzone"
                    onClick={() => fileInputRef.current?.click()}
                    onDrop={handleDrop}
                    onDragOver={handleDragOver}
                    className="border-2 border-dashed border-slate-700 hover:border-emerald-500/70 bg-slate-950/70 hover:bg-slate-950 p-6 rounded-xl cursor-pointer text-center transition-all group"
                  >
                    <div className="flex justify-center mb-2">
                      <div className="p-3 bg-slate-800/80 group-hover:bg-emerald-500/10 rounded-full text-slate-400 group-hover:text-emerald-400 transition-colors">
                        <UploadCloud className="w-6 h-6" />
                      </div>
                    </div>
                    <p className="text-xs font-semibold text-slate-200">
                      Click to browse <span className="text-slate-400 font-normal">or drag & drop</span>
                    </p>
                    <p className="text-[10px] text-slate-500 mt-1">
                      Supports JPEG, PNG, WEBP images from TACO or street surveys
                    </p>
                  </div>
                ) : (
                  <div className="p-3 bg-slate-950 border border-slate-800 rounded-xl flex items-center justify-between">
                    <div className="flex items-center space-x-3 overflow-hidden">
                      {detectPreviewUrl && (
                        <img
                          src={detectPreviewUrl}
                          alt="Preview thumbnail"
                          className="w-12 h-12 object-cover rounded-lg border border-slate-800 flex-shrink-0"
                        />
                      )}
                      <div className="min-w-0">
                        <p className="text-xs font-medium text-slate-200 truncate">{detectFile.name}</p>
                        <p className="text-[10px] text-slate-500 font-mono">{(detectFile.size / 1024).toFixed(1)} KB</p>
                      </div>
                    </div>
                    <div className="flex items-center space-x-1.5 flex-shrink-0">
                      <button
                        onClick={() => fileInputRef.current?.click()}
                        className="text-xs text-slate-300 hover:text-white px-2.5 py-1 bg-slate-800 hover:bg-slate-700 rounded-lg transition-colors border border-slate-700"
                      >
                        Change
                      </button>
                      <button
                        onClick={handleResetImage}
                        title="Remove image"
                        className="p-1.5 text-slate-400 hover:text-rose-400 hover:bg-rose-950/50 rounded-lg transition-colors"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* Submit Button */}
              <button
                id="btn-run-detection"
                disabled={!detectFile || detectLoading}
                onClick={handleRunDetection}
                className={`w-full py-2.5 px-4 rounded-xl text-xs font-bold transition-all flex items-center justify-center space-x-2 shadow-lg ${!detectFile || detectLoading
                    ? 'bg-slate-800 text-slate-500 cursor-not-allowed border border-slate-700/50'
                    : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-emerald-950/60 hover:shadow-emerald-900/80 cursor-pointer border border-emerald-400/40'
                  }`}
              >
                {detectLoading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin text-white" />
                    <span>Running TACO YOLOv8 Inference...</span>
                  </>
                ) : (
                  <>
                    <Camera className="w-4 h-4" />
                    <span>Run YOLO Detection</span>
                  </>
                )}
              </button>

              {/* Error Message */}
              {detectError && (
                <div id="detect-error-banner" className="p-3 bg-rose-950/80 border border-rose-800 rounded-lg text-rose-300 text-xs flex items-center space-x-2">
                  <AlertTriangle className="w-4 h-4 flex-shrink-0 text-rose-400" />
                  <span>{detectError}</span>
                </div>
              )}

              {/* Detection Results */}
              {detectResult && (
                <div className="space-y-3 pt-2 border-t border-slate-800">
                  {/* Status Header */}
                  <div className="flex items-center justify-between bg-slate-950 p-2.5 rounded-lg border border-slate-800 text-xs">
                    <div className="flex items-center space-x-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      <span className="font-semibold text-slate-200">
                        {detectResult.final_detection_count > 0
                          ? `${detectResult.final_detection_count} Items Detected`
                          : 'Inference Complete'}
                      </span>
                    </div>
                    <div className="flex items-center space-x-1.5 text-[10px] font-mono text-slate-400">
                      <span className="bg-slate-900 px-2 py-0.5 rounded border border-slate-800">
                        Log #{detectResult.log_id}
                      </span>
                      <span>({detectResult.raw_detection_count} raw candidates)</span>
                      {detectResult.rejected_count !== undefined && detectResult.rejected_count > 0 && (
                        <span className="bg-rose-950/60 text-rose-300 px-1.5 py-0.5 rounded border border-rose-800/60 font-semibold">
                          {detectResult.rejected_count} rejected
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Zero Detection Banner */}
                  {detectResult.final_detection_count === 0 && (
                    <div id="zero-detection-banner" className="p-3 bg-amber-950/50 border border-amber-800/80 rounded-lg text-amber-200 text-xs flex items-start space-x-2">
                      <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                      <div>
                        <div className="font-bold text-amber-300">No waste detected above threshold</div>
                        <div className="text-[11px] text-amber-200/90 mt-0.5">
                          No objects satisfied conf ≥ {detectConfThreshold.toFixed(2)}. Try lowering the confidence slider and running again.
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Image & Bounding Box Overlay */}
                  {detectPreviewUrl && (
                    <div className="relative w-full rounded-xl overflow-hidden border border-slate-800 bg-black">
                      <img
                        id="detection-preview-img"
                        src={detectPreviewUrl}
                        alt="Detection output scene"
                        className="w-full h-auto block select-none"
                        onLoad={(e) => {
                          setImageDimensions({
                            width: e.currentTarget.naturalWidth || 416,
                            height: e.currentTarget.naturalHeight || 416,
                          });
                        }}
                      />

                      {/* SVG Bounding Boxes Overlay */}
                      <svg
                        id="detection-svg-overlay"
                        className="absolute inset-0 w-full h-full pointer-events-none"
                        viewBox={`0 0 ${imageDimensions.width} ${imageDimensions.height}`}
                      >
                        {detectResult.detections.map((det, idx) => {
                          const [x1, y1, x2, y2] = det.bbox;
                          const w = Math.max(2, x2 - x1);
                          const h = Math.max(2, y2 - y1);
                          const isHovered = hoveredDetectionIdx === idx;
                          const isNeedsReview = det.review_status === 'needs_review';

                          const colors = [
                            { stroke: '#34d399', fill: 'rgba(52, 211, 153, 0.20)', bg: '#059669' },
                            { stroke: '#38bdf8', fill: 'rgba(56, 189, 248, 0.20)', bg: '#0284c7' },
                            { stroke: '#fbbf24', fill: 'rgba(251, 191, 36, 0.20)', bg: '#d97706' },
                            { stroke: '#f43f5e', fill: 'rgba(244, 63, 94, 0.20)', bg: '#e11d48' },
                            { stroke: '#a855f7', fill: 'rgba(168, 85, 247, 0.20)', bg: '#7e22ce' },
                          ];
                          const col = isNeedsReview
                            ? { stroke: '#f59e0b', fill: 'rgba(245, 158, 11, 0.22)', bg: '#d97706' }
                            : colors[idx % colors.length];

                          const strokeColor = isHovered ? '#ffffff' : col.stroke;
                          const fillColor = isHovered ? 'rgba(255, 255, 255, 0.35)' : col.fill;
                          const strokeW = isHovered ? 3.5 : 2;

                          const tagY = Math.max(16, y1) - 4;
                          const tagX = Math.max(2, x1);

                          return (
                            <g
                              key={idx}
                              id={`bbox-group-${idx}`}
                              className="cursor-pointer pointer-events-auto"
                              onMouseEnter={() => setHoveredDetectionIdx(idx)}
                              onMouseLeave={() => setHoveredDetectionIdx(null)}
                            >
                              {/* Bounding Box Rect */}
                              <rect
                                x={x1}
                                y={y1}
                                width={w}
                                height={h}
                                fill={fillColor}
                                stroke={strokeColor}
                                strokeWidth={strokeW}
                                strokeDasharray={isNeedsReview ? '5 3' : undefined}
                                rx={2}
                              />
                              {/* Tag pill background */}
                              <rect
                                x={tagX}
                                y={tagY - 14}
                                width={Math.min(280, Math.max(80, (det.class_name.length + (isNeedsReview ? 10 + (det.review_reason ? det.review_reason.length : 0) : 0)) * 6.5 + 48))}
                                height={15}
                                fill={isHovered ? (isNeedsReview ? '#b45309' : '#10b981') : col.bg}
                                rx={3}
                              />
                              {/* Tag text */}
                              <text
                                x={tagX + 4}
                                y={tagY - 3}
                                fill="#ffffff"
                                fontSize="9.5"
                                fontFamily="monospace"
                                fontWeight="bold"
                              >
                                {det.class_name} {(det.confidence * 100).toFixed(1)}%{isNeedsReview ? ` [Review${det.review_reason ? `: ${det.review_reason}` : ''}]` : ''}
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                    </div>
                  )}

                  {/* Structured Detections Table */}
                  {detectResult.final_detection_count > 0 && (
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-[11px] text-slate-400 font-semibold px-1">
                        <span>Detected Objects ({detectResult.final_detection_count})</span>
                        <span className="font-mono text-[10px]">Hover row to highlight</span>
                      </div>
                      <div className="overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
                        <table className="w-full text-left text-xs" id="detections-table">
                          <thead className="bg-slate-900/80 text-slate-400 border-b border-slate-800 text-[10px] uppercase font-mono">
                            <tr>
                              <th className="py-2 px-2.5">#</th>
                              <th className="py-2 px-2.5">Class</th>
                              <th className="py-2 px-2.5">Review Status</th>
                              <th className="py-2 px-2.5 text-right">Confidence</th>
                              <th className="py-2 px-2.5 text-right">Bounding Box [xyxy]</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800">
                            {detectResult.detections.map((det, idx) => {
                              const isHovered = hoveredDetectionIdx === idx;
                              const isNeedsReview = det.review_status === 'needs_review';
                              return (
                                <tr
                                  key={idx}
                                  id={`detection-row-${idx}`}
                                  onMouseEnter={() => setHoveredDetectionIdx(idx)}
                                  onMouseLeave={() => setHoveredDetectionIdx(null)}
                                  className={`transition-colors cursor-pointer ${isHovered
                                      ? (isNeedsReview ? 'bg-amber-950/60 text-amber-200' : 'bg-emerald-950/60 text-emerald-200')
                                      : 'hover:bg-slate-900 text-slate-300'
                                    }`}
                                >
                                  <td className="py-2 px-2.5 font-mono text-[11px] text-slate-400">{idx + 1}</td>
                                  <td className="py-2 px-2.5 font-medium">
                                    <span className="inline-block px-1.5 py-0.5 rounded bg-slate-800 text-slate-200 text-[11px]">
                                      {det.class_name}
                                    </span>
                                  </td>
                                  <td className="py-2 px-2.5">
                                    {isNeedsReview ? (
                                      <span className="inline-flex items-center gap-1.5 px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px] font-semibold border border-amber-500/40">
                                        <span>Needs Review</span>
                                        {det.review_reason && (
                                          <span className="font-mono text-[9px] text-amber-400 font-normal">({det.review_reason})</span>
                                        )}
                                      </span>
                                    ) : (
                                      <span className="inline-flex items-center px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-semibold border border-emerald-500/40">
                                        Accepted
                                      </span>
                                    )}
                                  </td>
                                  <td className={`py-2 px-2.5 text-right font-mono font-bold ${isNeedsReview ? 'text-amber-400' : 'text-emerald-400'}`}>
                                    {(det.confidence * 100).toFixed(1)}%
                                  </td>
                                  <td className="py-2 px-2.5 text-right font-mono text-[10px] text-slate-500">
                                    [{det.bbox.join(', ')}]
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </aside>
      )}

      {/* Map Legend & Layer Toggle (Bottom Right - shifts left when side panel is open) */}
      <div
        className={`absolute bottom-6 transition-all duration-300 z-10 bg-slate-900/90 backdrop-blur-md p-3.5 rounded-xl shadow-2xl border border-slate-700/60 text-xs text-slate-200 max-w-xs w-full ${selectedWard || showDetectPanel ? 'right-6 md:right-[29.5rem]' : 'right-6'
          }`}
      >
        <div className="flex items-center justify-between mb-2.5 pb-2 border-b border-slate-800">
          <span className="text-[11px] font-semibold text-slate-400">Map Layer</span>
          <button
            id="toggle-complaint-clusters"
            type="button"
            onClick={() => setShowClusters((prev) => !prev)}
            className={`px-2.5 py-1 rounded-md text-[11px] font-semibold border transition-colors ${showClusters
                ? 'bg-rose-950/80 text-rose-200 border-rose-700/80'
                : 'bg-slate-800 hover:bg-slate-700 text-slate-300 border-slate-700'
              }`}
          >
            Complaint clusters {showClusters ? 'ON' : 'OFF'}
          </button>
        </div>

        {showClusters ? (
          <div className="space-y-2">
            <div className="flex items-center justify-between font-bold text-slate-300">
              <span>Complaint clusters ({clustersData?.month ?? ''})</span>
              <span className="text-[10px] text-slate-400 font-mono">
                {clustersData ? `I=${clustersData.global_morans_i?.toFixed(3)} p=${clustersData.global_p_value?.toFixed(3)}` : '...'}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono">
              <div className="flex items-center space-x-1.5">
                <span className="w-3 h-3 rounded-sm bg-[#e11d48] inline-block flex-shrink-0" />
                <span>high-high ({clustersData?.type_counts?.['high-high'] ?? 0})</span>
              </div>
              <div className="flex items-center space-x-1.5">
                <span className="w-3 h-3 rounded-sm bg-[#2563eb] inline-block flex-shrink-0" />
                <span>low-low ({clustersData?.type_counts?.['low-low'] ?? 0})</span>
              </div>
              <div className="flex items-center space-x-1.5">
                <span className="w-3 h-3 rounded-sm bg-[#f59e0b] inline-block flex-shrink-0" />
                <span>high-low ({clustersData?.type_counts?.['high-low'] ?? 0})</span>
              </div>
              <div className="flex items-center space-x-1.5">
                <span className="w-3 h-3 rounded-sm bg-[#06b6d4] inline-block flex-shrink-0" />
                <span>low-high ({clustersData?.type_counts?.['low-high'] ?? 0})</span>
              </div>
              <div className="flex items-center space-x-1.5 col-span-2">
                <span className="w-3 h-3 rounded-sm bg-[#475569] inline-block flex-shrink-0" />
                <span>not significant ({clustersData?.type_counts?.['not significant'] ?? 0})</span>
              </div>
            </div>
            {clustersData?.note && (
              <p className="text-[10px] text-amber-300/90 leading-snug">{clustersData.note}</p>
            )}
            <p className="text-[10px] text-slate-400 leading-snug pt-1 border-t border-slate-800">
              Clusters of neighbouring wards with similar complaint counts. Counts reflect reporting as well as waste, and ward size and shape affect the result. Not confirmed blackspots.
            </p>
          </div>
        ) : (
          <>
            <div
              className="flex items-center justify-between font-bold text-slate-300 mb-2"
              title="Rank-based score for a complaint surge next month. Not a calibrated probability."
            >
              <span className="flex items-center space-x-1 cursor-help">
                <BarChart2 className="w-3.5 h-3.5 text-amber-400" />
                <span>Surge score (uncalibrated)</span>
                <HelpCircle className="w-3 h-3 text-slate-400" />
              </span>
              <span className="text-[10px] text-slate-400 font-mono">198 Wards</span>
            </div>

            {/* Color Gradient Ramp */}
            <div className="h-3 w-full rounded-md bg-gradient-to-r from-[#fef0d9] via-[#fc8d59] to-[#7f0000] border border-slate-700/50 mb-1.5" />
            <div className="flex justify-between text-[10px] font-mono text-slate-400">
              <span>Low (&lt;0.15)</span>
              <span>Med (0.15)</span>
              <span>High (0.30)</span>
              <span>Peak (0.75+)</span>
            </div>

            <div className="mt-3 pt-2.5 border-t border-slate-800 flex items-center justify-between text-[11px]">
              <div className="flex items-center space-x-1.5">
                <div className="w-3 h-3 rounded-xs border-2 border-[#450a0a] bg-rose-950/60" />
                <span>Top 25% Flagged Boundary</span>
              </div>
              <span className="font-mono text-rose-400 font-bold">50 Wards</span>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

// -------------------------------------------------------------------------
// SVG Historical Trend Chart Component
// -------------------------------------------------------------------------
function WardHistoryChart({
  history,
  onHoverPoint,
}: {
  history: MonthlyHistoryItem[];
  onHoverPoint: (pt: MonthlyHistoryItem | null) => void;
}) {
  const width = 360;
  const height = 130;
  const padX = 24;
  const padY = 18;

  const maxVal = Math.max(10, ...history.map((h) => h.garbage_complaints));
  const count = history.length;

  const getX = (idx: number) => padX + (idx / (count - 1)) * (width - 2 * padX);
  const getY = (val: number) => height - padY - (val / maxVal) * (height - 2 * padY);

  const pointsStr = history.map((h, i) => `${getX(i)},${getY(h.garbage_complaints)}`).join(' ');

  return (
    <div className="w-full relative">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto overflow-visible select-none">
        {/* Background Grid lines */}
        {[0, 0.5, 1.0].map((ratio, idx) => {
          const y = height - padY - ratio * (height - 2 * padY);
          return (
            <line
              key={idx}
              x1={padX}
              y1={y}
              x2={width - padX}
              y2={y}
              stroke="#334155"
              strokeDasharray="3 3"
              strokeWidth="0.75"
            />
          );
        })}

        {/* Primary Trend Line */}
        <polyline
          fill="none"
          stroke="#38bdf8"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={pointsStr}
        />

        {/* Data Points & Markers */}
        {history.map((h, idx) => {
          const cx = getX(idx);
          const cy = getY(h.garbage_complaints);
          const isSurge = h.is_blackspot_next_month_v2 === 1;
          const isArtifact = h.data_quality_flag;

          return (
            <g
              key={idx}
              className="cursor-pointer transition-transform duration-150 hover:scale-125"
              onMouseEnter={() => onHoverPoint(h)}
              onMouseLeave={() => onHoverPoint(null)}
            >
              {/* Data Quality Artifact Highlight (Amber Square / Warning Aura) */}
              {isArtifact && (
                <rect
                  x={cx - 5}
                  y={cy - 5}
                  width={10}
                  height={10}
                  fill="#f59e0b"
                  stroke="#fef3c7"
                  strokeWidth="1.2"
                  rx={2}
                />
              )}

              {/* Blackspot Surge Highlight (Red Glowing Circle) */}
              {isSurge && !isArtifact && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={5}
                  fill="#f43f5e"
                  stroke="#ffe4e6"
                  strokeWidth="1.5"
                />
              )}

              {/* Standard Normal Point */}
              {!isSurge && !isArtifact && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={3}
                  fill="#38bdf8"
                  stroke="#0284c7"
                  strokeWidth="1.2"
                />
              )}
            </g>
          );
        })}
      </svg>

      {/* X-Axis Month Labels */}
      <div className="flex justify-between text-[9px] font-mono text-slate-500 px-2 mt-1">
        <span>Jan &apos;23</span>
        <span>Jan &apos;24</span>
        <span>Jan &apos;25</span>
        <span>Jan &apos;26</span>
        <span>Jul &apos;26</span>
      </div>
    </div>
  );
}
