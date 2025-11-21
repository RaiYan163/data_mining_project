document.getElementById("uploadForm").addEventListener("submit", function (e) {
    e.preventDefault();

    let fileInput = document.getElementById("csv_file");
    if (fileInput.files.length === 0) {
        alert("Please select a CSV file.");
        return;
    }

    let formData = new FormData();
    formData.append("csv_file", fileInput.files[0]);

    fetch("/upload", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === "success") {
            document.getElementById("result").innerHTML = `
                <p><strong>${data.message}</strong></p>
                <p style="color:#666;">Data uploaded successfully. Functionality for Prediction, Clustering, and Tree will be implemented.</p>
                <h3>Data Preview Visualization</h3>
                <img src="${data.plot}" class="plot-img">
            `;
        } else {
            document.getElementById("result").innerHTML = `
                <p style="color:red;">${data.message}</p>
            `;
        }
    })
    .catch(err => {
        console.error(err);
        alert("Upload failed");
    });
});
