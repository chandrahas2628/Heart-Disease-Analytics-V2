/* =====================================================
   Heart Disease Analytics - Global JavaScript
   ===================================================== */

document.addEventListener("DOMContentLoaded", () => {

    console.log("Heart Disease Analytics loaded successfully.");

    highlightActiveNav();

    initializeTooltips();

    createBackToTopButton();

});


/* =====================================================
   Highlight Active Navigation Link
   ===================================================== */

function highlightActiveNav() {

    const currentPath = window.location.pathname;

    const navLinks = document.querySelectorAll(".navbar-nav .nav-link");

    navLinks.forEach(link => {

        if (link.getAttribute("href") === currentPath) {

            link.classList.add("active");

        }

    });

}


/* =====================================================
   Bootstrap Tooltips
   ===================================================== */

function initializeTooltips() {

    const tooltipTriggerList = document.querySelectorAll('[data-bs-toggle="tooltip"]');

    [...tooltipTriggerList].map(element => new bootstrap.Tooltip(element));

}


/* =====================================================
   Back to Top Button
   ===================================================== */

function createBackToTopButton() {

    const button = document.createElement("button");

    button.innerHTML = '<i class="bi bi-arrow-up"></i>';

    button.id = "backToTop";

    button.className = "btn btn-primary";

    document.body.appendChild(button);

    button.style.position = "fixed";
    button.style.bottom = "20px";
    button.style.right = "20px";
    button.style.display = "none";
    button.style.borderRadius = "50%";
    button.style.width = "50px";
    button.style.height = "50px";
    button.style.zIndex = "9999";

    window.addEventListener("scroll", () => {

        if (window.scrollY > 300) {

            button.style.display = "block";

        } else {

            button.style.display = "none";

        }

    });

    button.addEventListener("click", () => {

        window.scrollTo({

            top: 0,

            behavior: "smooth"

        });

    });

}