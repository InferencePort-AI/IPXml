use std::collections::HashMap;
use eframe::egui;
use ipxml_engine::{ModelEntry, PipelineRunner, is_visible};
use ipxml_schema::{InputSpec, IpxmlApp, OutputSpec};
use ipxml_ui_core::{InputValue, OutputValue, UiBackend, UiContext, find_input, find_output, input_value_for_spec, output_value_for_spec};
use rfd::FileDialog;

pub struct EguiBackend {
    app: IpxmlApp,
    models: Vec<ModelEntry>,
    labels: HashMap<String, Vec<String>>,
}

impl EguiBackend {
    pub fn new(
        app: IpxmlApp,
        models: Vec<ModelEntry>,
        labels: HashMap<String, Vec<String>>,
    ) -> Self {
        Self {
            app,
            models,
            labels,
        }
    }
}

impl UiBackend for EguiBackend {
    fn run(self: Box<Self>, _ctx: UiContext) {
        let app = self.app;
        let models = self.models;
        let labels = self.labels;

        let title = app.name.clone();

        let native_options = eframe::NativeOptions::default();

        eframe::run_native(
            &title,
            native_options,
            Box::new(|_cc| Box::new(EguiApp::new(app, models, labels))),
        )
        .unwrap();
    }
}

struct EguiApp {
    app: IpxmlApp,
    state: AppState,
    runner: Option<PipelineRunner>,
    style_applied: bool,
    labels: HashMap<String, Vec<String>>,
}

struct AppState {
    inputs: HashMap<String, InputValue>,
    outputs: HashMap<String, OutputValue>,
    status: String,
}

impl EguiApp {
    fn new(app: IpxmlApp, models: Vec<ModelEntry>, labels: HashMap<String, Vec<String>>) -> Self {
        let mut inputs = HashMap::new();
        for spec in &app.inputs {
            inputs.insert(spec.id.clone(), input_value_for_spec(spec));
        }

        let mut outputs = HashMap::new();
        for spec in &app.outputs {
            let mut value = output_value_for_spec(spec);
            set_output_status(&mut value, "Awaiting model output.");
            outputs.insert(spec.id.clone(), value);
        }

        let mut state = AppState {
            inputs,
            outputs,
            status: String::new(),
        };

        let runner = match PipelineRunner::new(models) {
            Ok(runner) => Some(runner),
            Err(err) => {
                state.status = format!("Failed to init ONNX runtime: {err}");
                None
            }
        };

        Self {
            app,
            state,
            runner,
            style_applied: false,
            labels,
        }
    }
}

impl eframe::App for EguiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.style_applied {
            apply_style(ctx);
            self.style_applied = true;
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            let (app, state) = (&self.app, &mut self.state);

            header(ui, app);

            ui.separator();

            if app.layout.rows.is_empty() {
                section_title(ui, "Inputs");
                for input in &app.inputs {
                    render_input(ui, state, input);
                    ui.add_space(6.0);
                }
                ui.add_space(8.0);
                section_title(ui, "Outputs");
                for output in &app.outputs {
                    render_output(ui, state, output);
                    ui.add_space(6.0);
                }
            } else {
                for (row_idx, row) in app.layout.rows.iter().enumerate() {
                    if row_idx > 0 {
                        ui.add_space(8.0);
                    }
                    ui.horizontal_wrapped(|ui| {
                        for id in &row.components {
                            render_component(ui, app, state, id);
                        }
                    });
                }
            }

            ui.separator();

            run_section(ui, app, state, &mut self.runner, &self.labels);

            if !state.status.is_empty() {
                ui.add_space(6.0);
                ui.colored_label(egui::Color32::from_rgb(180, 80, 40), &state.status);
            }
        });
    }
}

fn render_component(ui: &mut egui::Ui, app: &IpxmlApp, state: &mut AppState, id: &str) {
    if let Some(input) = find_input(app, id) {
        render_input(ui, state, input);
    } else if let Some(output) = find_output(app, id) {
        render_output(ui, state, output);
    } else {
        ui.colored_label(egui::Color32::YELLOW, format!("Unknown component id: {id}"));
    }
}

fn render_input(ui: &mut egui::Ui, state: &mut AppState, spec: &InputSpec) {
    if !is_visible(spec.when.as_deref(), spec.rules.as_deref(), &state.inputs) {
        return;
    }
    let value = state
        .inputs
        .entry(spec.id.clone())
        .or_insert_with(|| input_value_for_spec(spec));

    card(ui, |ui| {
        match (spec.kind.trim().to_ascii_lowercase().as_str(), value) {
            ("number_list" | "number_vector" | "vector", InputValue::NumberList(values)) => {
                ui.label(&spec.label);
                render_number_list_editor(ui, spec, values);
            }
            ("text" | "string", InputValue::Text(current)) => {
                ui.label(&spec.label);
                ui.text_edit_singleline(current);
            }
            ("textarea", InputValue::Text(current)) => {
                ui.label(&spec.label);
                ui.text_edit_multiline(current);
            }
            ("number" | "float" | "int" | "integer", InputValue::Number(current)) => {
                ui.label(&spec.label);
                ui.add(egui::DragValue::new(current).speed(0.05));
            }
            ("bool" | "boolean", InputValue::Bool(current)) => {
                ui.checkbox(current, &spec.label);
            }
            ("checkbox", InputValue::Bool(current)) => {
                ui.checkbox(current, &spec.label);
            }
            ("multiple_choice", InputValue::Choice(current)) => {
                ui.label(&spec.label);
                let selected = current.clone();
                egui::ComboBox::from_id_source(format!("choice_{}", spec.id))
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        if let Some(choices) = &spec.choices {
                            for choice in choices {
                                let value =
                                    choice.value.clone().unwrap_or_else(|| choice.id.clone());
                                ui.selectable_value(current, value, &choice.label);
                            }
                        }
                    });
            }
            ("multi_select", InputValue::Choices(current)) => {
                ui.label(&spec.label);
                if let Some(choices) = &spec.choices {
                    for choice in choices {
                        let value = choice.value.clone().unwrap_or_else(|| choice.id.clone());
                        let mut selected = current.contains(&value);
                        if ui.checkbox(&mut selected, &choice.label).changed() {
                            if selected {
                                if !current.contains(&value) {
                                    current.push(value.clone());
                                }
                            } else {
                                current.retain(|v| v != &value);
                            }
                        }
                    }
                }
            }
            ("image" | "file" | "path", InputValue::ImagePath(current)) => {
                ui.label(&spec.label);
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_sized(
                            [90.0, 32.0],
                            egui::Button::new("Upload").fill(accent_color()),
                        )
                        .clicked()
                    {
                        if let Some(file) = FileDialog::new().pick_file() {
                            *current = file.display().to_string();
                        }
                    }
                    ui.text_edit_singleline(current);
                });
            }
            ("audio", InputValue::AudioPath(current))
            | ("video", InputValue::VideoPath(current)) => {
                ui.label(&spec.label);
                ui.horizontal(|ui| {
                    if ui
                        .add_sized(
                            [90.0, 32.0],
                            egui::Button::new("Upload").fill(accent_color()),
                        )
                        .clicked()
                    {
                        if let Some(file) = FileDialog::new().pick_file() {
                            *current = file.display().to_string();
                        }
                    }
                    ui.text_edit_singleline(current);
                });
            }
            (_, InputValue::Text(current)) => {
                ui.label(format!("{} ({})", spec.label, spec.kind));
                ui.text_edit_singleline(current);
            }
            (_, InputValue::NumberList(values)) => {
                ui.label(format!("{} ({})", spec.label, spec.kind));
                render_number_list_editor(ui, spec, values);
            }
            _ => {
                ui.label(format!("{} ({})", spec.label, spec.kind));
                ui.label("Unsupported input type.");
            }
        }
    });
}

fn render_number_list_editor(ui: &mut egui::Ui, spec: &InputSpec, values: &mut Vec<f64>) {
    if let Some(fields) = &spec.fields {
        if values.len() != fields.len() {
            *values = fields
                .iter()
                .map(|field| field.default.unwrap_or(0.0))
                .collect::<Vec<_>>();
        }
        for (idx, field) in fields.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(&field.label);
                ui.add(egui::DragValue::new(&mut values[idx]).speed(0.05));
            });
        }
        return;
    }

    if values.is_empty() {
        let n = spec.tensor.as_ref().and_then(|t| t.shape.as_ref()).and_then(|s| ipxml_engine::bounded_elements(s).ok()).unwrap_or(1).min(4096);
        values.resize(n, 0.0);
    }
    for (idx, value) in values.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.label(format!("Value {}", idx + 1));
            ui.add(egui::DragValue::new(value).speed(0.05));
        });
    }
}

fn render_output(ui: &mut egui::Ui, state: &mut AppState, spec: &OutputSpec) {
    if !is_visible(spec.when.as_deref(), spec.rules.as_deref(), &state.inputs) {
        return;
    }
    let value = state
        .outputs
        .entry(spec.id.clone())
        .or_insert_with(|| output_value_for_spec(spec));

    card(ui, |ui| {
        match (spec.kind.trim().to_ascii_lowercase().as_str(), value) {
            ("text" | "label" | "string", OutputValue::Text(current)) => {
                ui.label(&spec.label);
                ui.label(current.as_str());
            }
            ("number" | "float" | "int" | "integer", OutputValue::Number(current)) => {
                ui.label(&spec.label);
                ui.label(format!("{current:.4}"));
            }
            ("image" | "file" | "path", OutputValue::ImagePath(current)) => {
                ui.label(&spec.label);
                ui.label(current.as_str());
            }
            ("audio", OutputValue::AudioPath(current))
            | ("video", OutputValue::VideoPath(current)) => {
                ui.label(&spec.label);
                ui.label(current.as_str());
            }
            (_, OutputValue::Tensor { shape, data }) => {
                ui.label(&spec.label);
                ui.label(format!("Shape: {shape:?}; {} values", data.len()));
                ui.label(format!("{:?}", &data[..data.len().min(32)]));
            }
            (_, OutputValue::ClassScores(scores)) => {
                ui.label(&spec.label);
                egui::Grid::new(format!("scores_{}", spec.id))
                    .striped(true)
                    .show(ui, |ui| {
                        ui.label("Label");
                        ui.label("Score");
                        ui.end_row();
                        for (label, score) in scores.iter().take(20) {
                            ui.label(label);
                            ui.label(format!("{score:.4}"));
                            ui.end_row();
                        }
                    });
            }
            (_, OutputValue::Text(current)) => {
                ui.label(format!("{} ({})", spec.label, spec.kind));
                ui.label(current.as_str());
            }
            _ => {
                ui.label(format!("{} ({})", spec.label, spec.kind));
                ui.label("Unsupported output type.");
            }
        }
    });
}

fn run_section(
    ui: &mut egui::Ui,
    app: &IpxmlApp,
    state: &mut AppState,
    runner: &mut Option<PipelineRunner>,
    labels: &HashMap<String, Vec<String>>,
) {
    ui.horizontal(|ui| {
        let run_button = egui::Button::new("Run Model")
            .fill(accent_color())
            .rounding(egui::Rounding::same(10.0));
        if ui.add_sized([140.0, 36.0], run_button).clicked() {
            if let Some(runner) = runner {
                match runner.run(app, &state.inputs, labels) {
                    Ok(outputs) => {
                        state.outputs = outputs;
                        state.status.clear();
                    }
                    Err(err) => {
                        state.status = format!("Run failed: {err}");
                    }
                }
            } else {
                state.status = "ONNX runtime not available.".to_string();
            }
        }
        ui.label("Preprocessing and inference execute locally.");
    });
}

fn header(ui: &mut egui::Ui, app: &IpxmlApp) {
    ui.horizontal(|ui| {
        ui.heading(&app.name);
        if let Some(version) = &app.version {
            ui.label(format!("v{version}"));
        }
    });
    ui.label("IPXml runtime");
}

fn section_title(ui: &mut egui::Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(
        egui::RichText::new(title)
            .size(16.0)
            .color(egui::Color32::from_rgb(60, 70, 90))
            .strong(),
    );
    ui.add_space(4.0);
}

fn card(ui: &mut egui::Ui, content: impl FnOnce(&mut egui::Ui)) {
    let frame = egui::Frame::none()
        .fill(egui::Color32::from_rgb(255, 255, 255))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgb(220, 226, 235),
        ))
        .rounding(egui::Rounding::same(12.0))
        .inner_margin(egui::Margin::same(12.0));
    frame.show(ui, content);
}

fn accent_color() -> egui::Color32 {
    egui::Color32::from_rgb(64, 130, 255)
}

fn apply_style(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(12.0, 10.0);
    style.spacing.button_padding = egui::vec2(12.0, 8.0);
    style.spacing.window_margin = egui::Margin::same(16.0);
    style
        .text_styles
        .insert(egui::TextStyle::Heading, egui::FontId::proportional(28.0));
    style
        .text_styles
        .insert(egui::TextStyle::Body, egui::FontId::proportional(15.0));
    style
        .text_styles
        .insert(egui::TextStyle::Button, egui::FontId::proportional(15.0));

    let mut visuals = egui::Visuals::light();
    visuals.window_rounding = egui::Rounding::same(12.0);
    visuals.widgets.inactive.rounding = egui::Rounding::same(8.0);
    visuals.widgets.hovered.rounding = egui::Rounding::same(8.0);
    visuals.widgets.active.rounding = egui::Rounding::same(8.0);
    visuals.panel_fill = egui::Color32::from_rgb(245, 247, 250);
    visuals.window_fill = egui::Color32::from_rgb(250, 252, 255);
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(255, 255, 255);
    visuals.widgets.inactive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(220, 226, 235));
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(238, 244, 255);
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(230, 238, 255);
    visuals.selection.bg_fill = egui::Color32::from_rgb(207, 225, 255);
    visuals.selection.stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(120, 160, 255));

    style.visuals = visuals;
    ctx.set_style(style);
}

fn set_output_status(value: &mut OutputValue, status: &str) {
    match value {
        OutputValue::Text(current) => {
            current.clear();
            current.push_str(status);
        }
        OutputValue::Number(current) => {
            *current = 0.0;
        }
        OutputValue::Tensor { shape, data } => { shape.clear(); data.clear(); }
        OutputValue::ImagePath(current) => {
            current.clear();
        }
        OutputValue::ClassScores(current) => {
            current.clear();
        }
        OutputValue::AudioPath(current) | OutputValue::VideoPath(current) => {
            current.clear();
        }
    }
}

