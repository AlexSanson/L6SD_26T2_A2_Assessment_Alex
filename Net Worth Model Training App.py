import os
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import pandas as pd

# File pathing
MODEL_FILE_NAME = os.path.join(os.path.dirname(__file__), "best_net_worth_model.pkl")
SCALER_FILE_NAME = os.path.join(os.path.dirname(__file__), "net_worth_scaler.pkl")


def load_model_info():


    if not os.path.exists(MODEL_FILE_NAME):
        raise FileNotFoundError(f"File not found: {MODEL_FILE_NAME}")

    if not os.path.exists(SCALER_FILE_NAME):
        raise FileNotFoundError(f"File not found: {SCALER_FILE_NAME}")

    model_info = joblib.load(MODEL_FILE_NAME)
    scaler = joblib.load(SCALER_FILE_NAME)

    return {
        **model_info,
        "scaler": scaler,
    }

def encode_prediction_data(data, encoders):
    encoded = data.copy()

    for column, label in encoders["label"].items():
        encoded[column] = encoded[column].astype(str)
        encoded[column] = label.transform(encoded[column])

    one_hot_cols = encoders["one_hot_cols"]
    if one_hot_cols:
        encoded[one_hot_cols] = encoded[one_hot_cols].astype(str)
        one_hot_values = encoders["one_hot"].transform(encoded[one_hot_cols])

        try:
            one_hot_names = encoders["one_hot"].get_feature_names_out(one_hot_cols)
        except AttributeError:
            one_hot_names = encoders["one_hot"].get_feature_names(one_hot_cols)

        one_hot_data = pd.DataFrame(one_hot_values, columns=one_hot_names, index=encoded.index)
        encoded = encoded.drop(columns=one_hot_cols)
        encoded = pd.concat([encoded, one_hot_data], axis=1)

    return encoded.reindex(columns=encoders["encoded_columns"], fill_value=0)


class NetWorthApp(tk.Tk):
    def __init__(self, model_info):
        super().__init__()

        self.title("Net Worth Predictor")
        self.geometry("560x620")
        self.minsize(480, 520)

        self.model = model_info["model"]
        self.model_name = model_info["model_name"]
        self.scaler = model_info["scaler"]
        self.encoders = model_info["encoders"]
        self.original_columns = model_info["original_columns"]
        self.number_columns = model_info["number_columns"]
        self.text_columns = model_info["text_columns"]
        self.feature_ranges = model_info["feature_ranges"]
        self.feature_options = model_info["feature_options"]
        self.entries = {}

        self.result_var = tk.StringVar(value="Enter client details and click Predict.")
        self.model_var = tk.StringVar(value=f"Model: {self.model_name}")

        self.configure(bg="#eef2f3")
        self.create_styles()
        self.create_widgets()

    def create_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Main.TFrame", background="#eef2f3")
        style.configure("Panel.TFrame", background="#ffffff", relief="flat")
        style.configure("Title.TLabel", background="#eef2f3", foreground="#1d2733", font=("Segoe UI", 18, "bold"))
        style.configure("Subtitle.TLabel", background="#eef2f3", foreground="#506070", font=("Segoe UI", 10))
        style.configure("Field.TLabel", background="#ffffff", foreground="#1d2733", font=("Segoe UI", 10, "bold"))
        style.configure("Hint.TLabel", background="#ffffff", foreground="#66788a", font=("Segoe UI", 9))
        style.configure("Result.TLabel", background="#ffffff", foreground="#116149", font=("Segoe UI", 14, "bold"))
        style.configure("TButton", font=("Segoe UI", 11, "bold"), padding=(12, 8))
        style.map("TButton", background=[("active", "#1f7a5c")], foreground=[("active", "#ffffff")])

    def create_widgets(self):
        main = ttk.Frame(self, padding=24, style="Main.TFrame")
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="Net Worth Predictor", style="Title.TLabel").pack(anchor="w")
        ttk.Label(main, textvariable=self.model_var, style="Subtitle.TLabel").pack(anchor="w", pady=(4, 18))

        panel = ttk.Frame(main, padding=20, style="Panel.TFrame")
        panel.pack(fill="both", expand=True)

        fields_canvas = tk.Canvas(panel, bg="#ffffff", highlightthickness=0)
        fields_scrollbar = ttk.Scrollbar(panel, orient="vertical", command=fields_canvas.yview)
        fields_frame = ttk.Frame(fields_canvas, style="Panel.TFrame")
        fields_window = fields_canvas.create_window((0, 0), window=fields_frame, anchor="nw")

        fields_canvas.configure(yscrollcommand=fields_scrollbar.set)
        fields_canvas.pack(side="left", fill="both", expand=True)
        fields_scrollbar.pack(side="right", fill="y")

        fields_frame.bind(
            "<Configure>",
            lambda event: fields_canvas.configure(scrollregion=fields_canvas.bbox("all")),
        )
        fields_canvas.bind(
            "<Configure>",
            lambda event: fields_canvas.itemconfigure(fields_window, width=event.width),
        )
        fields_canvas.bind_all(
            "<MouseWheel>",
            lambda event: fields_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units"),
        )

        for row, feature in enumerate(self.original_columns):
            label = ttk.Label(fields_frame, text=feature, style="Field.TLabel")
            label.grid(row=row * 2, column=0, sticky="w", pady=(0, 4), padx=(0, 12))

            variable = tk.StringVar()
            field = self.create_input(fields_frame, feature, variable)
            field.grid(row=row * 2, column=1, sticky="ew", pady=(0, 4))
            self.entries[feature] = variable

            hint = ttk.Label(fields_frame, text=self.get_hint_text(feature), style="Hint.TLabel")
            hint.grid(row=row * 2 + 1, column=1, sticky="w", pady=(0, 12))

        fields_frame.columnconfigure(1, weight=1)

        actions = ttk.Frame(main, padding=(20, 0, 20, 20), style="Panel.TFrame")
        actions.pack(fill="x")

        predict_button = ttk.Button(actions, text="Predict", command=self.predict_net_worth)
        predict_button.pack(fill="x", pady=(12, 14))

        result_label = ttk.Label(actions, textvariable=self.result_var, style="Result.TLabel", wraplength=460)
        result_label.pack(anchor="w")

    def create_input(self, parent, feature, variable):
        if feature in self.text_columns:
            field = ttk.Combobox(
                parent,
                textvariable=variable,
                values=self.feature_options[feature],
                state="readonly",
            )
            variable.set("")
            return field

        return ttk.Entry(parent, textvariable=variable)

    def get_hint_text(self, feature):
        if feature in self.text_columns:
            options = self.feature_options[feature]
            if len(options) <= 4:
                return f"Options: {', '.join(options)}"

            return f"Choose one of {len(options)} saved values."

        range_info = self.feature_ranges[feature]
        min_value = range_info["min"]
        max_value = range_info["max"]
        return f"Value range: {min_value:,.2f} to {max_value:,.2f}"

    def predict_net_worth(self):
        values = {}

        for feature, variable in self.entries.items():
            raw_value = variable.get().strip()
            if not raw_value:
                messagebox.showwarning("Missing value", f"Please enter a value for {feature}.")
                return

            if feature in self.text_columns:
                if raw_value not in self.feature_options[feature]:
                    messagebox.showerror("Invalid value", f"Please choose a valid value for {feature}.")
                    return

                values[feature] = raw_value
                continue

            try:
                value = float(raw_value)
            except ValueError:
                messagebox.showerror("Invalid value", f"{feature} must be a number.")
                return

            range_info = self.feature_ranges[feature]
            min_value = range_info["min"]
            max_value = range_info["max"]

            if value < min_value or value > max_value:
                messagebox.showerror(
                    "Value out of range",
                    f"{feature} must be between {min_value:,.2f} and {max_value:,.2f}.",
                )
                return

            values[feature] = value

        input_data = pd.DataFrame([values], columns=self.original_columns)
        encoded_input = encode_prediction_data(input_data, self.encoders)
        scaled_input = self.scaler.transform(encoded_input)
        prediction = self.model.predict(scaled_input)[0]

        self.result_var.set(f"Predicted net worth: ${prediction:,.2f}")


def main():
    try:
        model_info = load_model_info()
    except Exception as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Unable to start app", str(error))
        root.destroy()
        return

    app = NetWorthApp(model_info)
    app.mainloop()


if __name__ == "__main__":
    main()
