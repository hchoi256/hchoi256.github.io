<h2 id="publications" style="margin: 2px 0 6px;">Publications</h2>
<div class="publication-filter" role="group" aria-label="Filter publications" markdown="0">
<input type="radio" name="publication-filter" id="publication-all" class="publication-filter-input" checked="checked" />
<label for="publication-all" class="publication-filter-pill">All</label>
<input type="radio" name="publication-filter" id="publication-selected" class="publication-filter-input" />
<label for="publication-selected" class="publication-filter-pill">Selected</label>
<p class="publication-legend"><em><strong>*:</strong> denotes equal contribution. <strong>†:</strong> denotes corresponding author.</em></p>

<div class="publications">
<ol class="bibliography">

{% for link in site.data.publications.main %}

<li class="publication-item{% if link.selected == true and link.badge_type != "preprint" and link.conference_short != "Preprint" %} is-selected{% endif %}">
<div class="pub-row">
  <div class="col-sm-3 abbr" style="position: relative;padding-right: 15px;padding-left: 15px;">
    {% if link.image %}
    <img src="{{ link.image }}" class="teaser img-fluid z-depth-1" alt="Teaser for {{ link.title | escape }}">
    {% if link.conference_short or link.workshop_short %}
    <div class="publication-badge-stack">
      {% if link.conference_short %}
      {% assign badge_type = link.badge_type | default: "main" %}
      {% if link.conference_short == "Preprint" %}{% assign badge_type = "preprint" %}{% endif %}
      <span class="badge venue-badge venue-badge--{{ badge_type }}">{{ link.conference_short }}</span>
      {% endif %}
      {% if link.workshop_short %}
      <span class="badge venue-badge venue-badge--workshop">{{ link.workshop_short }}</span>
      {% endif %}
    </div>
    {% endif %}
    {% endif %}
  </div>
  <div class="col-sm-9" style="position: relative;padding-right: 15px;padding-left: 20px;">
      {% assign title_url = link.pdf | default: link.page %}
      <div class="title">
        {% if title_url %}
        <a href="{{ title_url }}">{{ link.title }}</a>
        {% else %}
        {{ link.title }}
        {% endif %}
      </div>
      <div class="author">{{ link.authors }}</div>
      {% if link.special_note %}
      <div class="periodical">{{ link.special_note }}</div>
      {% endif %}
      {% if link.notes %}
      <div class="periodical"><strong class="site-accent accent-oral">🎉 {{ link.notes }}</strong></div>
      {% endif %}
      <div class="periodical"><em>{{ link.conference }}</em></div>
    <div class="links">
      {% if link.demo %}
      <a href="{{ link.demo }}" class="btn btn-sm z-depth-0" role="button" target="_blank" style="font-size:12px;">Demo</a>
      {% endif %}
      {% if link.pdf %}
      <a href="{{ link.pdf }}" class="btn btn-sm z-depth-0" role="button" target="_blank" style="font-size:12px;">PDF</a>
      {% endif %}
      {% if link.code %}
      <a href="{{ link.code }}" class="btn btn-sm z-depth-0" role="button" target="_blank" style="font-size:12px;">Code</a>
      {% endif %}
      {% if link.page %}
      <a href="{{ link.page }}" class="btn btn-sm z-depth-0" role="button" target="_blank" style="font-size:12px;">Project Page</a>
      {% endif %}
      {% if link.dataset %}
      <a href="{{ link.dataset }}" class="btn btn-sm z-depth-0" role="button" target="_blank" style="font-size:12px;">Dataset</a>
      {% endif %}
      {% if link.bibtex %}
      <a href="{{ link.bibtex }}" class="btn btn-sm z-depth-0" role="button" target="_blank" style="font-size:12px;">BibTex</a>
      {% endif %}
      {% if link.others %}
      {{ link.others }}
      {% endif %}
    </div>
  </div>
</div>
</li>

{% endfor %}

</ol>
</div>
</div>
