from pathlib import Path
from docx import Document
from docx.shared import Pt

# Output path
out = Path.cwd() / 'po_pso_attainment.docx'

def make_doc(path: Path):
    doc = Document()
    doc.add_heading('PO / PSO Attainment Table', level=1)
    doc.add_paragraph('Attainment levels: 0 = not mapped; 1 = slightly mapped; 2 = moderately mapped; 3 = highly mapped.')

    # Table header + rows
    headers = ['PO / PSO', 'Attainment Level (0–3)', 'Justification']
    rows = [
        ('PO1 (Engineering knowledge)', '3', "Implemented two technical pipelines (HOG+SVM and MobileNetV2), applied image-processing (OpenCV/Pillow), and used ML frameworks (scikit-learn, TensorFlow). Demonstrates strong application of engineering fundamentals."),
        ('PO2 (Problem analysis)', '3', "Diagnosed and fixed real issues (corrupt JPEGs, TF decode errors, HDF5 deserialization), designed PRE-SCAN repair and fallback model-loading—clear evidence of problem analysis and root-cause resolution."),
        ('PO3 (Design / development of solutions)', '3', "Designed and implemented end-to-end reproducible training, evaluation, and CLI prediction pipelines with model checkpointing and history saving. Code and notebook produce usable artifacts."),
        ('PO4 (Investigation / experimentation)', '2', "Performed experiments (baseline HOG+SVM vs. transfer learning), captured training history and evaluation metrics; further systematic hyperparameter sweeps could increase attainment."),
        ('PO5 (Modern tool usage)', '3', "Used modern tools/libraries (TensorFlow/Keras, scikit-learn, OpenCV, Pillow, joblib, matplotlib) and dataset utilities, showing high competence with contemporary tooling."),
        ('PO6 (Ethics / professional responsibility)', '1', "Project touches medical imaging; basic care taken (no public data leaks in repo), but no formal ethics/privacy assessment, de-identification, or clinical validation—limited mapping."),
        ('PO7 (Communication / reporting)', '2', "Created a reproducible analysis notebook, a CLI predictor, and a Word-friendly project report draft—good documentation and presentation, could expand with formal user manual."),
        ('PO8 (Project management / teamwork)', '2', "Code organized with scripts, notebook, and README; suggested venv usage and checkpoints. No formal issue tracking, CI, or collaborative workflow evidence—moderate mapping."),
        ('PO9 (Lifelong learning / self-improvement)', '2', "Incorporated new troubleshooting methods (resave images, HDF5 fallback), researched API differences—demonstrates learning during project."),
        ('PO10 (Sustainability / environmental awareness)', '0', "Project scope (image classification) does not explicitly address sustainability or environmental impact. No mapping."),
        ('PO11 (Entrepreneurship / project economics)', '0', "No work on cost analysis, business model, or deployment economics; not mapped."),
        ('PO12 (Societal / health impact)', '2', "Application domain (fracture detection) has potential clinical benefit; initial technical prototype provided, but no clinical validation or regulatory steps performed—partial mapping."),
        ('PSO1 (Domain-specific competence — ML & Imaging)', '3', "Directly aligns: implemented image processing, feature-based and deep-learning approaches, evaluation metrics and sample visualizations—highly mapped."),
        ('PSO2 (Software development & deployment skills)', '3', "Produced runnable scripts, CLI predictor, robust model-loading logic, and reproducible notebook; artifacts ready for local deployment/experimentation—highly mapped.")
    ]

    table = doc.add_table(rows=1, cols=3)
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        for paragraph in hdr_cells[i].paragraphs:
            for run in paragraph.runs:
                run.font.bold = True
                run.font.size = Pt(10)

    for r in rows:
        row_cells = table.add_row().cells
        row_cells[0].text = r[0]
        row_cells[1].text = r[1]
        row_cells[2].text = r[2]
        # reduce font size for justification column
        for paragraph in row_cells[2].paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(9)

    doc.add_page_break()
    doc.save(path)
    print(f'Wrote: {path}')

if __name__ == '__main__':
    make_doc(out)
