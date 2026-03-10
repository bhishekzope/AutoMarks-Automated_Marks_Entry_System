from flask import Flask, request, render_template, jsonify, send_file
import os
import werkzeug
import uuid
from processor import process_image, export_to_excel

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    roll_number = request.form.get('roll_number', 'Unknown')
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    if file:
        filename = werkzeug.utils.secure_filename(file.filename)
        ext = os.path.splitext(filename)[1]
        unique_id = str(uuid.uuid4())
        unique_filename = unique_id + ext
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        try:
            results, total, debug_filename = process_image(filepath)
            
            excel_filename = 'marks_database.xlsx'
            excel_path = os.path.join(app.config['UPLOAD_FOLDER'], excel_filename)
            export_to_excel(roll_number, results, total, excel_path)
            
            return render_template('result.html', results=results, total=total, roll_number=roll_number, excel_file=excel_filename, debug_img=debug_filename)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({'error': str(e)})

@app.route('/download/<filename>')
def download_file(filename):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    return send_file(filepath, as_attachment=True)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
